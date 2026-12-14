"""peel_fix.py LAYERS.npz INIT.npy OUT.npz [--stride 2] [--tol 1.5] [--seam] : incremental, never-revising front growth of a surface in a slab.
INIT.npy = height map (stack index, nan = unknown) at full resolution: those pixels are kept fixed. Phase A grows through exposed
(air -> papyrus) crossings only, until exhaustion ; phase B (--seam) then also uses dark-seam candidates ; A and B alternate until nothing grows.
No ink information. Output: heights (stride grid, float32), cls (0 fixed / 1 air / 2 seam)."""
import sys, argparse, time, numpy as np
sys.dont_write_bytecode = True
ap = argparse.ArgumentParser(); ap.add_argument('layers'); ap.add_argument('init'); ap.add_argument('out'); ap.add_argument('--stride', type=int, default=2); ap.add_argument('--tol', type=float, default=1.5)
ap.add_argument('--seam', action='store_true'); ap.add_argument('--seamring', type=int, default=6); a = ap.parse_args(); s = a.stride
z = np.load(a.layers); D, H, W = map(int, z['shape']); k = z['sub'].astype(np.float32); y = z['y'].astype(np.int64); x = z['x'].astype(np.int64); cl = z['cls'] if 'cls' in z.files else np.ones(len(k), np.uint8)
m = (y % s == 0) & (x % s == 0); y = y[m] // s; x = x[m] // s; k = k[m]; cl = cl[m]; Hh, Wh = (H + s - 1) // s, (W + s - 1) // s
pix = y * Wh + x; order = np.lexsort((k, pix)); pix = pix[order]; k = k[order]; cl = cl[order]
first = np.r_[True, pix[1:] != pix[:-1]]; start = np.nonzero(first)[0]; rank = np.arange(len(pix)) - np.repeat(start, np.diff(np.r_[start, len(pix)])); K = int(rank.max()) + 1
X = np.full((Hh * Wh, K), np.nan, np.float32); X[pix, rank] = k; C = np.zeros((Hh * Wh, K), np.uint8); C[pix, rank] = cl
init = np.load(a.init)[::s, ::s][:Hh, :Wh].astype(np.float32).reshape(-1); Hm = init.copy(); cls = np.zeros(Hh * Wh, np.uint8); fixed = np.isfinite(Hm)
NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]; t0 = time.time()
def grow(front, use_seam, maxit=10 ** 9):
    n = 0; it = 0
    while len(front) and it < maxit:
        it += 1; fy, fx = np.divmod(front, Wh); cand = []
        for dy, dx in NB:
            yy, xx = fy + dy, fx + dx; ok = (yy >= 0) & (yy < Hh) & (xx >= 0) & (xx < Wh); cand.append(yy[ok] * Wh + xx[ok])
        cand = np.unique(np.concatenate(cand)); cand = cand[np.isnan(Hm[cand])]
        if not len(cand): break
        cy, cx = np.divmod(cand, Wh); acc = np.zeros(len(cand), np.float32); cnt = np.zeros(len(cand), np.float32)
        for dy, dx in NB:
            yy, xx = cy + dy, cx + dx; ok = (yy >= 0) & (yy < Hh) & (xx >= 0) & (xx < Wh); v = np.full(len(cand), np.nan, np.float32); v[ok] = Hm[yy[ok] * Wh + xx[ok]]
            f = np.isfinite(v); acc[f] += v[f]; cnt[f] += 1
        pred = acc / np.maximum(cnt, 1); d = np.abs(X[cand] - pred[:, None]); d[np.isnan(d)] = 1e9
        if not use_seam: d[C[cand] != 1] = 1e9
        j = d.argmin(1); dm = d[np.arange(len(cand)), j]; ok = dm <= a.tol; new = cand[ok]
        Hm[new] = X[new, j[ok]]; cls[new] = C[new, j[ok]]; front = new; n += len(new)
    return n
def boundary():
    known = np.isfinite(Hm).reshape(Hh, Wh); from scipy import ndimage as ndi
    return np.nonzero((known & ~ndi.binary_erosion(known)).reshape(-1))[0]
tot = 0
for rnd in range(200):
    nA = grow(boundary(), False); nB = grow(boundary(), True, maxit=a.seamring) if a.seam else 0; tot += nA + nB
    if rnd < 3 or rnd % 10 == 0: print('round', rnd, 'air', nA, 'seam-phase', nB, 't', round(time.time() - t0), flush=True)
    if nA + nB == 0: break
new = np.isfinite(Hm) & ~fixed
print('PEEL_FIX_DONE new px', int(new.sum()), 'new mm2', round(new.sum() * s * s * 9.362e-3 ** 2, 2), 'air', int((cls == 1).sum()), 'seam', int((cls == 2).sum()))
np.savez_compressed(a.out, heights=Hm.reshape(Hh, Wh), cls=cls.reshape(Hh, Wh), fixed=fixed.reshape(Hh, Wh), stride=s, shape=np.array([D, H, W]))
