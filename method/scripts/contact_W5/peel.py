"""peel.py LAYERS.npz OUT.npz [--stride 2] [--tol 2.0] [--seed y,x,k] : peel the stack of lamella top faces into single-valued,
height-continuous surfaces by seeded front growth (no ink information used). Surface 1 is grown from the given seed."""
import sys, os, argparse, time, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
ap = argparse.ArgumentParser(); ap.add_argument('layers'); ap.add_argument('out'); ap.add_argument('--stride', type=int, default=2); ap.add_argument('--tol', type=float, default=2.0)
ap.add_argument('--seed', default='1769,2295,48'); ap.add_argument('--minpx', type=int, default=4000); ap.add_argument('--maxsurf', type=int, default=400); ap.add_argument('--grid', type=int, default=40)
a = ap.parse_args(); s = a.stride
z = np.load(a.layers); D, H, W = z['shape']; k = z['sub'].astype(np.float32); y = z['y'].astype(np.int64); x = z['x'].astype(np.int64)
m = (y % s == 0) & (x % s == 0); y = y[m] // s; x = x[m] // s; k = k[m]
Hh, Wh = (H + s - 1) // s, (W + s - 1) // s
pix = y * Wh + x; order = np.lexsort((k, pix)); pix = pix[order]; k = k[order]
first = np.r_[True, pix[1:] != pix[:-1]]; start = np.nonzero(first)[0]; rank = np.arange(len(pix)) - np.repeat(start, np.diff(np.r_[start, len(pix)]))
K = int(rank.max()) + 1; print('crossings', len(pix), 'max per pixel', K, flush=True)
X = np.full((Hh * Wh, K), np.nan, np.float32); X[pix, rank] = k
NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
def grow(seed_p, seed_k):
    Hm = np.full(Hh * Wh, np.nan, np.float32); slot = np.full(Hh * Wh, -1, np.int16)
    j = int(np.nanargmin(np.abs(X[seed_p] - seed_k))); Hm[seed_p] = X[seed_p, j]; slot[seed_p] = j
    front = np.array([seed_p]); n = 1
    while len(front):
        fy, fx = np.divmod(front, Wh); cand = []
        for dy, dx in NB:
            yy, xx = fy + dy, fx + dx; ok = (yy >= 0) & (yy < Hh) & (xx >= 0) & (xx < Wh); cand.append((yy[ok] * Wh + xx[ok]))
        cand = np.unique(np.concatenate(cand)); cand = cand[np.isnan(Hm[cand])]
        if not len(cand): break
        cy, cx = np.divmod(cand, Wh); acc = np.zeros(len(cand), np.float32); cnt = np.zeros(len(cand), np.float32)
        for dy, dx in NB:
            yy, xx = cy + dy, cx + dx; ok = (yy >= 0) & (yy < Hh) & (xx >= 0) & (xx < Wh)
            v = np.full(len(cand), np.nan, np.float32); v[ok] = Hm[yy[ok] * Wh + xx[ok]]
            f = np.isfinite(v); acc[f] += v[f]; cnt[f] += 1
        pred = acc / np.maximum(cnt, 1)
        d = np.abs(X[cand] - pred[:, None]); d[np.isnan(d)] = 1e9
        j = d.argmin(1); dm = d[np.arange(len(cand)), j]; ok = dm <= a.tol
        new = cand[ok]; Hm[new] = X[new, j[ok]]; slot[new] = j[ok]; front = new; n += len(new)
    return Hm, slot, n
t0 = time.time(); surfs = []
sy, sx, sk = map(float, a.seed.split(',')); seeds = [(int(sy // s) * Wh + int(sx // s), sk)]
# further seeds: coarse grid, every crossing still unused
gy, gx = np.meshgrid(np.arange(a.grid // 2, Hh, a.grid), np.arange(a.grid // 2, Wh, a.grid), indexing='ij'); gp = (gy * Wh + gx).ravel()
si = 0; heights = []; areas = []
def run(p, kk):
    global X
    if not np.isfinite(X[p]).any(): return
    Hm, slot, n = grow(p, kk)
    f = slot >= 0; X[np.nonzero(f)[0], slot[f]] = np.nan       # remove used crossings
    if n >= a.minpx:
        heights.append(Hm.reshape(Hh, Wh).astype(np.float16)); areas.append(n)
        print('surface', len(heights), 'px', n, 'area_mm2', round(n * s * s * 9.362e-3 ** 2, 2), 'mean k', round(float(np.nanmean(Hm)), 1), 't', round(time.time() - t0), flush=True)
run(*seeds[0])
for p in gp:
    while np.isfinite(X[p]).any() and len(heights) < a.maxsurf:
        kk = X[p][np.isfinite(X[p])][0]; run(p, kk)
print('surfaces', len(heights), 'total area mm2', round(sum(areas) * s * s * 9.362e-3 ** 2, 1), flush=True)
np.savez_compressed(a.out, heights=np.stack(heights), areas=np.array(areas), stride=s, shape=np.array([D, H, W]))
