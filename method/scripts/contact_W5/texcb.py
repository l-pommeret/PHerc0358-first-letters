#!/usr/bin/env python3
"""texcb.py STACK.npy GEOM.npz LABEL.npz OUT_PREFIX [--planes 0,5] [--dil ...] [--mingap 5] [--shift dy,dx] [--iters 3000]
Cover-blind local texture classifier. Input = planes of the written lamella itself (default d = 0..+4 : interface and inside; nothing
of the air side, so a neighbouring lamella lying on the face cannot be seen). Small receptive field (cannot learn letter shapes).
Weak labels = reader map, used ONLY where the face is free (gap above the face >= mingap voxels). Spatial 4-fold over row bands:
every pixel is predicted by a network that never saw its band. Reports held-out AUC separately for free pixels, thin-gap pixels
(gap 1-2) and contact pixels.  --shift : control with translated labels."""
import os, sys, argparse, time, fcntl
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '4'
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('stack'); ap.add_argument('geom'); ap.add_argument('label'); ap.add_argument('out')
ap.add_argument('--centre', type=int, default=12); ap.add_argument('--shift', default='0,0'); ap.add_argument('--iters', type=int, default=3000)
ap.add_argument('--dil', default='1,2,4,8,8,4,2,1'); ap.add_argument('--width', type=int, default=32); ap.add_argument('--patch', type=int, default=256)
ap.add_argument('--planes', default='0,5'); ap.add_argument('--mingap', type=int, default=5); ap.add_argument('--bounds', default=''); ap.add_argument('--full', action='store_true'); ap.add_argument('--train', default='free')
a = ap.parse_args()
import subprocess
if 'CUDA_VISIBLE_DEVICES' not in os.environ:
    q = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip().splitlines()
    os.environ['CUDA_VISIBLE_DEVICES'] = min(q, key=lambda s: int(s.split(',')[1])).split(',')[0].strip()
import torch, torch.nn as nn, torch.nn.functional as F
from scipy import ndimage as ndi
T = '/dev/shm/pommeret_fable0358_contact'; os.makedirs(T, exist_ok=True)
DIL = tuple(map(int, a.dil.split(','))); RF = 1 + 2 * sum(DIL)
def net(cin):
    L = []; c = cin
    for d in DIL: L += [nn.Conv2d(c, a.width, 3, padding=d, dilation=d), nn.BatchNorm2d(a.width), nn.ReLU(inplace=True)]; c = a.width
    L += [nn.Conv2d(a.width, 1, 1)]; return nn.Sequential(*L)
def auc(score, lab):
    if lab.sum() < 20 or (~lab).sum() < 20: return float('nan')
    o = np.argsort(score); r = np.empty(len(o)); r[o] = np.arange(len(o)); n1 = lab.sum(); n0 = len(lab) - n1
    return float((r[lab].sum() - n1 * (n1 - 1) / 2) / max(n1 * n0, 1))
def main():
    st = np.load(a.stack, mmap_mode='r'); g = np.load(a.geom); valid = g['valid']; sup = g['support']; gapw = g['gapw']; C = a.centre
    lab = np.nan_to_num(np.load(a.label)['array'].astype(np.float32)); H, W = valid.shape
    p0, p1 = map(int, a.planes.split(',')); X = np.stack([np.asarray(st[C + d]) for d in range(p0, p1)]); cin = X.shape[0]
    er = lambda m, k=3: ndi.binary_erosion(m, iterations=k)
    free = er(valid & sup & (gapw >= a.mingap)); thin = er(valid & sup & (gapw >= 1) & (gapw <= 2), 2); cont = er(valid & ~sup, 2); mid = er(valid & sup & (gapw >= 3) & (gapw < a.mingap), 2)
    print('px free', int(free.sum()), 'mid', int(mid.sum()), 'thin', int(thin.sum()), 'contact', int(cont.sum()), 'cin', cin, 'RF', RF, flush=True)
    y = np.clip((lab - 0.3) / 0.4, 0, 1); dy, dx = map(int, a.shift.split(','))
    ytrain = np.roll(y, (dy, dx), (0, 1)) if (dy or dx) else y
    if a.bounds: b = list(map(int, a.bounds.split(',')))
    else:
        cum = np.cumsum(free.sum(1)); b = [0] + [int(np.searchsorted(cum, cum[-1] * q)) for q in (.25, .5, .75)] + [H]
    print('row fold bounds', b, flush=True)
    dev = 'cuda'; pred = np.zeros((H, W), np.float32); Xt = torch.from_numpy(X); folds = [None] if a.full else list(range(len(b) - 1))
    for f in folds:
        torch.manual_seed(358 + (f or 0)); rng = np.random.default_rng(358 + (f or 0)); m = net(cin).to(dev); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=a.iters)
        tr = {'free': free, 'thin': thin, 'all': er(valid & sup)}[a.train].copy()
        if f is not None: tr[max(0, b[f] - RF - 13):min(H, b[f + 1] + RF + 13)] = False
        ys, xs = np.nonzero(tr[::16, ::16]); ys = ys * 16; xs = xs * 16; P = a.patch; t0 = time.time()
        for it in range(a.iters):
            idx = rng.integers(0, len(ys), 12); xb = []; yb = []; mb = []
            for i in idx:
                r0 = int(np.clip(ys[i] - P // 2 + rng.integers(-24, 24), 0, H - P)); c0 = int(np.clip(xs[i] - P // 2 + rng.integers(-24, 24), 0, W - P))
                k = int(rng.integers(0, 4)); fl = bool(rng.integers(0, 2))
                xx = np.rot90(X[:, r0:r0 + P, c0:c0 + P], k, (1, 2)); yy = np.rot90(ytrain[r0:r0 + P, c0:c0 + P], k); mm = np.rot90(tr[r0:r0 + P, c0:c0 + P], k)
                if fl: xx = xx[:, :, ::-1]; yy = yy[:, ::-1]; mm = mm[:, ::-1]
                xb.append(np.ascontiguousarray(xx)); yb.append(np.ascontiguousarray(yy)); mb.append(np.ascontiguousarray(mm))
            xb = torch.from_numpy(np.stack(xb)).to(dev).float() / 255.; yb = torch.from_numpy(np.stack(yb)).to(dev); mb = torch.from_numpy(np.stack(mb)).to(dev).float()
            gn = 1 + 0.3 * (torch.rand(len(idx), 1, 1, 1, device=dev) - .5); o = 0.10 * (torch.rand(len(idx), 1, 1, 1, device=dev) - .5); xb = xb * gn + o
            lo = m(xb)[:, 0]; w = mb * (1 + 4 * yb)
            loss = (F.binary_cross_entropy_with_logits(lo, yb, reduction='none') * w).sum() / w.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if it % 1000 == 0 or it == a.iters - 1: print('fold', f, 'it', it, 'loss %.4f' % loss.item(), 't %.0f' % (time.time() - t0), flush=True)
        m.eval(); torch.save({'state': m.state_dict(), 'dil': DIL, 'planes': (p0, p1), 'width': a.width}, f'{a.out}_fold{f}.pt')
        r0, r1 = (0, H) if f is None else (b[f], b[f + 1])
        with torch.no_grad():
            B = 1200
            for rr in range(r0, r1, B):
                for cc in range(0, W, B):
                    re, ce = min(r1, rr + B), min(W, cc + B); pr0, pr1, pc0, pc1 = max(0, rr - RF), min(H, re + RF), max(0, cc - RF), min(W, ce + RF); acc = 0
                    xin = Xt[:, pr0:pr1, pc0:pc1].to(dev).float()[None] / 255.
                    for k in range(4):
                        for fl in (False, True):
                            xi = torch.rot90(xin, k, (2, 3)); xi = xi.flip(3) if fl else xi; o = torch.sigmoid(m(xi)); o = o.flip(3) if fl else o; acc = acc + torch.rot90(o, -k, (2, 3))
                    o = (acc / 8)[0, 0].cpu().numpy(); pred[rr:re, cc:ce] = o[rr - pr0:rr - pr0 + (re - rr), cc - pc0:cc - pc0 + (ce - cc)]
        if f is not None:
            band = np.zeros((H, W), bool); band[r0:r1] = True
            for nm, msk in [('free', free), ('mid', mid), ('thin', thin), ('contact', cont)]:
                te = msk & band; s = pred[te][::3]; l = lab[te][::3]; k = (l > .5) | (l < .35)
                print('FOLD', f, nm, 'px', int(te.sum()), 'AUC %.4f' % auc(s[k], (l > .5)[k]), 'corr %.3f' % (np.corrcoef(s, l)[0, 1] if len(s) > 100 else np.nan), flush=True)
        del m; torch.cuda.empty_cache()
    pred[~valid] = np.nan; np.savez_compressed(a.out + ('_full' if a.full else '_cv') + '.npz', array=pred.astype(np.float16))
    if not a.full:
        for nm, msk in [('free', free), ('mid', mid), ('thin', thin), ('contact', cont)]:
            s = pred[msk][::3]; l = lab[msk][::3]; k = (l > .5) | (l < .35)
            print('ALL', nm, 'AUC %.4f' % auc(s[k], (l > .5)[k]), 'corr %.3f' % np.corrcoef(s, l)[0, 1], 'frac>0.5 %.4f' % (s > .5).mean(), 'label frac>0.5 %.4f' % (l > .5).mean(), flush=True)
    print('TEX_DONE', a.out, 'peakGiB %.2f' % (torch.cuda.max_memory_reserved() / 2**30), flush=True)
if __name__ == '__main__':
    with open(T + '/gpu.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX); main()
