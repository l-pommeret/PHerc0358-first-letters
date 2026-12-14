#!/usr/bin/env python3
"""peel_stack.py THICK.npy GEOM.npz OUT_PREFIX [--contact keep|cut] [--rescale] [--nopeel]
Digital removal of the lamella lying above the written face ("virtual delamination").
THICK: slab (2C+1,H,W) centred on the surface (plane C), index increasing INTO the papyrus (lower index = air side).
For every pixel: (1) find the dark gap (local minimum along depth) nearest above the prior surface, (2) re-measure the interface
just under it (also when the gap is too thin to reach the air level), (3) re-centre a 25-plane stack on that interface,
(4) replace everything above the gap (the neighbouring lamella) by air. No ink information is used.
Outputs OUT_stack.npy (25 planes, plane 12 = interface), OUT_geom.npz (Q, N, hs, valid, support=interface measured, gap class maps)."""
import sys, os, argparse
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import ndimage as ndi
from snaplib import recentre
ap = argparse.ArgumentParser(); ap.add_argument('thick'); ap.add_argument('geom'); ap.add_argument('out')
ap.add_argument('--contact', default='keep'); ap.add_argument('--rescale', action='store_true'); ap.add_argument('--nopeel', action='store_true')
ap.add_argument('--air', type=float, default=53.0); ap.add_argument('--noise', type=float, default=6.0); ap.add_argument('--seed', type=int, default=358)
ap.add_argument('--smooth', action='store_true'); ap.add_argument('--prom', type=float, default=15.0); ap.add_argument('--maxup', type=int, default=9)
a = ap.parse_args()
st = np.load(a.thick, mmap_mode='r'); D, HF, WF = st.shape; C = D // 2
g = np.load(a.geom); validF = g['valid']
_ys, _xs = np.nonzero(validF); BY0, BY1, BX0, BX1 = max(0, _ys.min() - 8), min(HF, _ys.max() + 9), max(0, _xs.min() - 8), min(WF, _xs.max() + 9)   # work on the bounding box only
st = st[:, BY0:BY1, BX0:BX1]; valid = validF[BY0:BY1, BX0:BX1]; H, W = valid.shape
UP, DN = 22, 20                       # planes kept: d = -UP .. +DN  (d<0 : air side)
A = np.array(st[C - UP:C + DN + 1]); n = A.shape[0]; z0 = UP   # index of d=0
G = np.empty(A.shape, np.float32)
for i in range(n): G[i] = ndi.gaussian_filter(A[i].astype(np.float32), 1.2)
def mx(lo, hi):                        # max of G over planes lo..hi (inclusive)
    return G[max(lo, 0):min(hi, n - 1) + 1].max(0)
# 1. gap minimum nearest to d0 = -1.5
dmin = np.full((H, W), np.nan, np.float32); gminv = np.full((H, W), np.nan, np.float32); belowmax = np.zeros((H, W), np.float32)
order = sorted(range(-a.maxup, 4), key=lambda d: abs(d + 1.5))
for d in order:
    i = z0 + d; v = G[i]
    bm = mx(i + 1, i + 4); am = mx(i - 4, i - 1)
    c = (v <= G[i - 1]) & (v <= G[i + 1]) & (bm - v >= a.prom) & ((v < 92) | (am - v >= 8))
    c &= np.isnan(dmin)
    dmin[c] = d; gminv[c] = v[c]; belowmax[c] = bm[c]
found = np.isfinite(dmin) & valid
# 2. interface under the gap: crossing of level L going down from the minimum
L = np.where(gminv < 85, 100.0, 0.5 * (gminv + belowmax)).astype(np.float32)
h = np.full((H, W), np.nan, np.float32)
di = np.where(found, dmin, 0).astype(np.int64)
prev = np.take_along_axis(G, (z0 + di)[None], 0)[0]
for s in range(1, 6):
    cur = np.take_along_axis(G, np.clip(z0 + di + s, 0, n - 1)[None], 0)[0]
    c = found & np.isnan(h) & (prev < L) & (cur >= L)
    h[c] = (di + s - 1 + (L - prev) / np.maximum(cur - prev, 1e-3))[c]
    prev = cur
ok = np.isfinite(h) & found
def nconv(x, m, sig):
    a_ = ndi.gaussian_filter(np.where(m, x, 0).astype(np.float32), sig); b_ = ndi.gaussian_filter(m.astype(np.float32), sig); return a_ / np.maximum(b_, 1e-6), b_
h16, w16 = nconv(h, ok, 16.0)
ok &= (np.abs(h - np.where(w16 > 0.02, h16, 0)) <= 3.0)       # reject jumps to another lamella
hm = np.where(ok, ndi.median_filter(np.where(ok, h, 0), 3), np.nan); ok &= np.isfinite(hm)
h4, w4 = nconv(hm, ok, 4.0); h16, w16 = nconv(hm, ok, 16.0); h48, w48 = nconv(hm, ok, 48.0)
hs = np.where(w4 > 0.3, h4, np.where(w16 > 0.05, h16, np.where(w48 > 0.01, h48, 0.0))); hs2 = ndi.gaussian_filter(hs, 3.0); hs = np.where(w4 > 0.6, hs, hs2).astype(np.float32)
# 3. top of the gap : first plane above the minimum where the smoothed grey is >= 85 (underside of the neighbouring lamella)
utop = np.full((H, W), 99, np.int16)
for s in range(1, 21):
    cur = np.take_along_axis(G, np.clip(z0 + di - s, 0, n - 1)[None], 0)[0]
    c = ok & (utop == 99) & (cur >= 85); utop[c] = s
gapw = np.where(ok, utop, 0).astype(np.int16)                  # planes of gap above the minimum (99 = open over 20 planes)
# cut plane (in d): everything with d <= dcut becomes air.  dcut = dmin - max(1, utop-1)
dcut = np.where(ok, dmin - np.maximum(1, utop - 1), np.nan).astype(np.float32)
opn = ok & (utop == 99); dcut[opn] = np.nan                     # nothing to remove where the face is open
if a.contact == 'cut':                                          # contact pixels: cut at the level interpolated from the neighbours
    m = ok & ~opn; rel = np.where(m, dmin - 1 - hs, 0); r6, wr = nconv(rel, m, 6.0)
    c = valid & ~ok; dcut[c] = (hs + np.where(wr > 0.02, r6, -2.0))[c]
print('valid px', int(valid.sum()), ' interface measured %.3f' % (ok[valid].mean()), ' open %.3f' % (opn[valid].mean()), ' peeled %.3f' % (np.isfinite(dcut)[valid].mean()),
      ' gap(1-2) %.3f gap(3-4) %.3f gap(5-8) %.3f gap(9-20) %.3f' % tuple(((gapw >= lo) & (gapw <= hi))[valid].mean() for lo, hi in [(1, 2), (3, 4), (5, 8), (9, 20)]), flush=True)
print('hs quantiles', np.percentile(hs[valid], [1, 5, 50, 95, 99]).round(2), ' dmin-hs quantiles', np.nanpercentile((dmin - hs)[ok], [1, 5, 50, 95, 99]).round(2), flush=True)
# 4. peel in the slab, then re-centre
rng = np.random.default_rng(a.seed)
if a.smooth and not a.nopeel:
    # smooth separation surface S through the gap minima (interpolated across contacts) ; onset of the neighbouring lamella above it
    dm = np.where(ok, ndi.median_filter(np.where(ok, dmin, -2.0), 5), 0); s2, ws2 = nconv(dm, ok, 2.0); s6, ws6 = nconv(dm, ok, 6.0); s16, ws16 = nconv(dm, ok, 16.0)
    Ssurf = np.where(ok & (ws2 > 0.5), s2, np.where(ws6 > 0.1, s6, np.where(ws16 > 0.02, s16, hs - 2.0))).astype(np.float32)
    on = np.full((H, W), 21, np.int16); thr = np.maximum(gminv + 20.0, 62.0)
    for s_ in range(1, 21):
        cur = np.take_along_axis(G, np.clip(z0 + di - s_, 0, n - 1)[None], 0)[0]
        c = ok & (on == 21) & (cur >= thr); on[c] = s_
    k = np.where(ok, on, 1).astype(np.float32); k = ndi.median_filter(k, 5); k = np.where(ok, k, 1.0)
    dcut = (Ssurf - k).astype(np.float32)                       # d <= dcut : air
    dcut[opn | (k >= 20)] = np.nan
    if a.contact != 'cut': dcut[valid & ~ok] = np.nan
    prof = [40.0, 46.0, 50.0, 52.0]
    for i in range(n):
        d = i - z0
        w = np.clip(dcut - d + 1, 0, 1); w = np.where(np.isfinite(dcut), w, 0).astype(np.float32)
        if not w.any(): continue
        j = np.clip(np.floor(np.where(np.isfinite(dcut), dcut, 0) - d), 0, 4).astype(np.int64)      # planes above the cut
        base = np.array(prof + [a.air], np.float32)[j]
        air = base + ndi.gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), 0.7) * a.noise * 1.9
        A[i] = np.clip((1 - w) * A[i] + w * air + 0.5, 0, 255).astype(np.uint8)
elif not a.nopeel:
    for i in range(n):
        d = i - z0
        w = np.clip(dcut - d + 1, 0, 1); w = np.where(np.isfinite(dcut), w, 0).astype(np.float32)   # 1 at d<=dcut, 0 at d>=dcut+1
        if not w.any(): continue
        air = a.air + ndi.gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), 0.7) * a.noise * 1.9
        A[i] = np.clip((1 - w) * A[i] + w * air + 0.5, 0, 255).astype(np.uint8)
    if a.rescale:                                               # thin gaps: stretch the dip so that the gap minimum reaches the air level
        thin = ok & ~opn & (gminv > 60)
        kk = np.where(thin, (belowmax - 45.0) / np.maximum(belowmax - gminv, 5.0), 1.0).astype(np.float32); kk = np.clip(kk, 1.0, 3.0)
        for i in range(n):
            d = i - z0
            m = thin & (d >= dmin - 1) & (d <= np.where(np.isfinite(h), h, 0) + 2)
            if m.any():
                v = A[i].astype(np.float32); A[i] = np.where(m, np.clip(belowmax - (belowmax - v) * kk, 0, 255), v).astype(np.uint8)
stack = recentre(A, hs + z0, 12); stack[:, ~valid] = 0; stack[(stack == 0) & valid[None]] = 1
def full(x, fillv=0):
    o = np.full(x.shape[:-2] + (HF, WF), fillv, x.dtype); o[..., BY0:BY1, BX0:BX1] = x; return o
np.save(a.out + '_stack.npy', full(stack))
Qp = g[a.pkey] if hasattr(a, 'pkey') else (g['Q'] if 'Q' in g.files else g['P'])
Nf = g['N']
Q = Qp.astype(np.float32) - full(hs)[None] * Nf.astype(np.float32)
np.savez_compressed(a.out + '_geom.npz', Q=Q, N=Nf, hs=full(hs), valid=validF, support=full(ok & valid), open=full(opn & valid), gapw=full(gapw), dmin=full(dmin.astype(np.float16), np.nan),
                    dcut=full(dcut.astype(np.float16), np.nan), gminv=full(gminv.astype(np.float16), np.nan), peeled=full(np.isfinite(dcut) & valid))
print('PEEL_DONE', a.out, flush=True)
