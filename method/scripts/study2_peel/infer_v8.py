#!/usr/bin/env python3
"""infer_v8.py STACK.npy OUTDIR TAG --centre C [--models ahn0,ahn1,ahn2,v8] [--faces reverse,forward] [--shuffle]
V8-in / A-hn (0306B winners' fine-tune) on a recentred stack, following the published recipe (64-px tiles, stride 21, Gaussian blend,
24 planes centred on the surface, clip 200). Frozen weights."""
import os, sys, argparse, json, time, fcntl, gc
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']: os.environ[k] = '2'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
T = '/dev/shm/pommeret_fable0358_2'; os.makedirs(T + '/tmp', exist_ok=True); os.makedirs(T + '/cache', exist_ok=True)
os.environ['XDG_CACHE_HOME'] = T + '/cache'; os.environ['TMPDIR'] = T + '/tmp'; os.environ['MPLCONFIGDIR'] = T + '/cache'
import numpy as np, torch
MODEL = {'v8': '/people/pommeret/vesuvius/models/v8in/model.safetensors'}
for k in range(3): MODEL[f'ahn{k}'] = f'/people/pommeret/vesuvius/models_ext/Prodigle__pherc0306b-ink-ahn/checkpoints/hn4_s{k}_final/model.safetensors'
class V8:
    def __init__(self, name):
        sys.path.insert(0, '/people/pommeret/vesuvius/models/v8in')
        from ink8um import InkDetector
        from ink8um.inference import gkern
        from safetensors.torch import load_file
        self.model = InkDetector(**json.load(open('/people/pommeret/vesuvius/models/v8in/config.json')))
        self.model.load_state_dict(load_file(MODEL[name]), strict=True); self.model = self.model.cuda().eval()
        blend = gkern(64, 3); self.blend = torch.from_numpy((blend / blend.max()).astype('float32')).cuda()
    @torch.inference_mode()
    def predict(self, win, valid, cov, batch=8):
        win = np.minimum(win, 200).astype('uint8'); d, h, w = win.shape; assert d == 24
        pts = [(y, x) for y in range(0, h - 63, 21) for x in range(0, w - 63, 21)]
        ii = np.pad(cov.astype('int64').cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        pts = [(y, x) for y, x in pts if ii[y + 64, x + 64] - ii[y, x + 64] - ii[y + 64, x] + ii[y, x] >= 1024]
        vol = torch.from_numpy(np.ascontiguousarray(win)).cuda(); num = torch.zeros((h, w), device='cuda'); den = num.clone(); ar = torch.arange(64, device='cuda')
        for b0 in range(0, len(pts), batch):
            pp = pts[b0:b0 + batch]; yy = torch.tensor([y for y, x in pp], device='cuda'); xx = torch.tensor([x for y, x in pp], device='cuda')
            inp = vol[:, yy[:, None, None] + ar[None, :, None], xx[:, None, None] + ar[None, None, :]].permute(1, 0, 2, 3).float() / 255.
            with torch.autocast('cuda', dtype=torch.float16): lg = self.model(inp)
            p = lg.float().sigmoid()[:, 0]
            for k, (y, x) in enumerate(pp):
                num[y:y + 64, x:x + 64] += p[k] * self.blend; den[y:y + 64, x:x + 64] += self.blend
        out = torch.where(den > 1e-9, num / den.clamp_min(1e-9), torch.nan).cpu().numpy(); out[~valid] = np.nan
        return out, len(pts)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stack'); ap.add_argument('out'); ap.add_argument('tag'); ap.add_argument('--centre', type=int, required=True)
    ap.add_argument('--models', default='ahn0'); ap.add_argument('--faces', default='reverse,forward'); ap.add_argument('--shuffle', action='store_true'); ap.add_argument('--batch', type=int, default=8)
    a = ap.parse_args(); assert os.path.realpath(a.out).startswith('/workdir/pommeret/ink0306/prix_out/fable0358_2')
    torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(11 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    full = np.load(a.stack, mmap_mode='r'); D, H, W = full.shape; s = a.centre - 12; assert s >= 0 and s + 24 <= D, (s, D)
    win = np.asarray(full[s:s + 24]); valid = np.asarray(full[a.centre]) > 0
    for name in a.models.split(','):
        m = V8(name)
        for face in a.faces.split(','):
            tag = f"{a.tag}_{name}_o+00_{face}" + ('_shuffle' if a.shuffle else '')
            if os.path.exists(f"{a.out}/{tag}.npz"): continue
            t0 = time.time(); w2 = win if face == 'forward' else win[::-1]
            perm = np.random.default_rng(358).permutation(24) if a.shuffle else np.arange(24); w2 = np.ascontiguousarray(w2[perm])
            mp, nt = m.predict(w2, valid, valid, batch=a.batch)
            np.savez_compressed(f"{a.out}/{tag}.tmp.npz", array=mp.astype(np.float16)); os.replace(f"{a.out}/{tag}.tmp.npz", f"{a.out}/{tag}.npz")
            print('MAP_DONE', tag, nt, round(time.time() - t0, 1), 'frac>0.5', round(float(np.nanmean(mp[valid] > 0.5)), 4), 'p99', round(float(np.nanpercentile(mp[valid], 99)), 3), 'peakGiB', round(torch.cuda.max_memory_reserved() / 2**30, 2), flush=True)
        del m; gc.collect(); torch.cuda.empty_cache()
    print('INFER_DONE', a.tag, flush=True)
if __name__ == '__main__':
    with open(T + '/gpu.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX); main()
