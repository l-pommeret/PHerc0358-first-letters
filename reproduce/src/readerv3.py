"""Reader V3 (villa flat ink model) inference on a CT stack, entirely on the GPU.

The model, its checkpoint loading, patch schedule, low-resolution occupancy mask, Hann blending and the robust
normalisation are those of the public `vesuvius` package (ScrollPrize/villa, `vesuvius/src`, commit given in
README.md), imported from $VILLA_SRC.  Only the tiling loop is re-implemented here, on the GPU, with the same maths
as villa's `ink_detection/inference/infer.py` (same origins, skip rules, blend and uint8 encoding of the map).
(Same code as the `VillaFast` class of method/scripts/final_X5/fastink_local.py, without the other models.)"""
from __future__ import annotations

import math, os, sys

import numpy as np
import torch
import torch.nn.functional as F

VILLA_SRC = os.environ.get('VILLA_SRC', '')
if VILLA_SRC and VILLA_SRC not in sys.path:
    sys.path.insert(0, VILLA_SRC)

DT = {'fp32': None, 'bf16': torch.bfloat16, 'fp16': torch.float16}


def mask_any_per_origin(mask, origins, p):
    """For each (y, x) origin: does mask[y:y+p, x:x+p] contain any True?  (integral image)"""
    m = np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    H, Wd = mask.shape
    out = np.zeros(len(origins), bool)
    for i, (y, x) in enumerate(origins):
        y1, x1 = min(H, y + p), min(Wd, x + p)
        out[i] = (m[y1, x1] - m[y, x1] - m[y1, x] + m[y, x]) > 0
    return out


def _pct_sorted(s, q):
    """numpy 'linear' percentile of each row of an already sorted (B, N) tensor."""
    N = s.shape[1]
    idx = q / 100.0 * (N - 1)
    lo = int(math.floor(idx)); hi = min(lo + 1, N - 1); f = idx - lo
    return s[:, lo] * (1 - f) + s[:, hi] * f


def robust_norm_gpu(x):
    """vesuvius normalize_robust (percentile 1/99 clip, median/MAD*1.4826, fallbacks) on a (B, ...) float32 batch."""
    B = x.shape[0]
    v = x.reshape(B, -1)
    s, _ = torch.sort(v, dim=1)
    lower, upper = _pct_sorted(s, 1.0), _pct_sorted(s, 99.0)
    std_pre = v.std(1, unbiased=False)
    c = torch.maximum(torch.minimum(s, upper[:, None]), lower[:, None])   # clipping keeps the order
    med = _pct_sorted(c, 50.0)
    dev, _ = torch.sort((c - med[:, None]).abs(), dim=1)
    scaled = 1.4826 * _pct_sorted(dev, 50.0)
    span = (upper - lower) / 2.0
    bad = ~torch.isfinite(scaled) | (scaled < 1e-6)
    fb = torch.where(std_pre >= 1e-6, std_pre, torch.where(span >= 1e-6, span, torch.ones_like(span)))
    scaled = torch.where(bad, fb, scaled)
    out = (torch.maximum(torch.minimum(v, upper[:, None]), lower[:, None]) - med[:, None]) / scaled[:, None]
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).reshape(x.shape)


TTA = {'none': [()], 'flip2': [(), (1, 2)], 'mirror4': [(), (1,), (2,), (1, 2)], 'yflip2': [(), (1,)]}


class ReaderV3:
    """Villa flat ink model with villa's pre/post-processing on the GPU."""

    def __init__(self, ckpt, amp='fp16', device='cuda'):
        from vesuvius.ink_detection.inference import infer as I
        self.I = I
        args = I.normalize_inference_paths(I.parse_args(['/dev/null', str(ckpt), '/dev/null', '--no-compile']))
        cfg = I.configure_model(args)
        self.cfg, self.device = cfg, device
        self.model = cfg.model.to(device).eval()
        self.amp = cfg.amp_dtype if amp == 'checkpoint' else DT[amp]
        self.fwd = self.model
        assert cfg.preprocessing == 'tifxyz_robust', cfg.preprocessing

    @torch.inference_mode()
    def predict(self, window, overlap=0.5, batch=16, tta='none', blend='hann'):
        """window = (root, win_np) with win_np a (Z, H, W) uint8 stack. Returns (HxW uint8 map encoded like villa's TIFF, n_patches_run)."""
        I, p = self.I, self.cfg.patch_size
        root, win_np = window
        Z, H, Wd = win_np.shape
        stride = I.resolve_patch_stride(patch_size=p, overlap=overlap, explicit_stride=None)
        occ, occ_scale, _ = I.build_lowres_block_mask(root, height=H, width=Wd, user_mask=None)
        blocks = I.iter_blocks((H, Wd), p, stride, occ, occ_scale)
        origins = [(b.y0, b.x0) for b in blocks]
        keep = mask_any_per_origin(win_np.max(0) > 0, origins, p)           # villa skips raw-empty patches
        blocks = [b for b, k in zip(blocks, keep) if k]
        vol = torch.from_numpy(np.ascontiguousarray(win_np)).to(self.device)
        wmap = I.compute_importance_map_2d(patch_size=(p, p), mode=blend).to(self.device)
        num = torch.zeros((H, Wd), dtype=torch.float32, device=self.device)
        den = torch.zeros((H, Wd), dtype=torch.float32, device=self.device)
        variants = TTA[tta]
        for b0 in range(0, len(blocks), batch):
            sel = blocks[b0:b0 + batch]
            patches = torch.zeros((batch, Z, p, p), dtype=torch.float32, device=self.device)
            for i, b in enumerate(sel):
                patches[i, :, :b.valid_h, :b.valid_w] = vol[:, b.y0:b.y0 + b.valid_h, b.x0:b.x0 + b.valid_w]
            img = robust_norm_gpu(patches)[:, None]                          # B,1,Z,p,p
            with torch.autocast('cuda', dtype=self.amp or torch.float32, enabled=self.amp is not None):
                acc = None
                for axes in variants:
                    x = img if not axes else torch.flip(img, [a + 2 for a in axes])
                    lg = self.fwd(x)
                    pr = lg.float().sigmoid()
                    if pr.shape[-2:] != (p, p):
                        pr = F.interpolate(pr, size=(p, p), mode='bilinear', align_corners=False)
                    dims = [2 if a == 1 else 3 for a in axes if a in (1, 2)]
                    pr = torch.flip(pr, dims) if dims else pr
                    acc = pr if acc is None else acc + pr
                prob = (acc / len(variants))[:, 0]
            for i, b in enumerate(sel):
                wgt = wmap[:b.valid_h, :b.valid_w]
                num[b.y0:b.y0 + b.valid_h, b.x0:b.x0 + b.valid_w] += prob[i, :b.valid_h, :b.valid_w] * wgt
                den[b.y0:b.y0 + b.valid_h, b.x0:b.x0 + b.valid_w] += wgt
        out = torch.where(den > 1e-6, num / den.clamp_min(1e-12), torch.zeros_like(num)).clamp(0, 1) * 255
        return out.to(torch.uint8).cpu().numpy(), len(blocks)
