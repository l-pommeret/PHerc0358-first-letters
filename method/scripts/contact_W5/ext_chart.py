#!/usr/bin/env python3
"""ext_chart.py OUT.npz r0,r1,c0,c1 fit_r0,fit_r1 : smooth polynomial chart (linear in rows, cubic in columns) fitted to the W2 surface on the
rows fit_r0..fit_r1 and extrapolated over rows r0..r1 (may exceed the W2 map). Keys P (3,h,w) zyx, N, valid, h0 (height of the known
W2 surface above the chart, in voxels along +N=air side; nan where W2 is not defined), origin (r0,c0)."""
import sys, numpy as np
g = np.load('/workdir/pommeret/ink0306/prix_out/fable0358_gauche/keep/Wv2_geom.npz'); Q = g['Q']; N = g['N'].astype(np.float32); valid = g['valid']; H, W = valid.shape
r0, r1, c0, c1 = map(int, sys.argv[2].split(',')); f0, f1 = map(int, sys.argv[3].split(','))
m = np.zeros_like(valid); m[f0:f1, c0:c1] = valid[f0:f1, c0:c1]; ys, xs = np.nonzero(m); sel = slice(None, None, 37); ys, xs = ys[sel], xs[sel]
def basis(r, c):
    r = (r - f1) / 500.0; c = (c - (c0 + c1) / 2) / 1000.0
    return np.stack([np.ones_like(r), r, c, c * c, c ** 3, r * c], -1)
B = basis(ys.astype(np.float64), xs.astype(np.float64)); coef = [np.linalg.lstsq(B, Q[k, ys, xs].astype(np.float64), rcond=None)[0] for k in range(3)]
res = np.stack([B @ coef[k] - Q[k, ys, xs] for k in range(3)]); print('fit residual rms (vox)', np.sqrt((res ** 2).sum(0).mean()), 'max', np.sqrt((res ** 2).sum(0)).max())
rr, cc = np.meshgrid(np.arange(r0, r1, dtype=np.float64), np.arange(c0, c1, dtype=np.float64), indexing='ij'); Bf = basis(rr, cc)
P = np.stack([Bf @ coef[k] for k in range(3)]).astype(np.float32)
dr = np.gradient(P, axis=1); dc = np.gradient(P, axis=2); n = np.cross(dr[::-1], dc[::-1], axisa=0, axisb=0, axisc=0)[::-1]; n /= np.linalg.norm(n, axis=0)
nm = N[:, ys, xs].mean(1); 
if (n[:, n.shape[1] // 4, n.shape[2] // 2] * nm).sum() < 0: n = -n
print('step along rows', np.linalg.norm(dr, axis=0).mean(), 'cols', np.linalg.norm(dc, axis=0).mean(), 'normal', n[:, 0, 0], 'W2 mean N', nm)
h0 = np.full(P.shape[1:], np.nan, np.float32); ra, rb = max(r0, 0), min(r1, H)
qk = Q[:, ra:rb, c0:c1]; vk = valid[ra:rb, c0:c1]; hh = ((qk - P[:, ra - r0:rb - r0]) * n[:, ra - r0:rb - r0]).sum(0); hh[~vk] = np.nan; h0[ra - r0:rb - r0] = hh
print('h0 quantiles', np.nanpercentile(h0, [1, 5, 50, 95, 99]))
np.savez_compressed(sys.argv[1], P=P, N=n.astype(np.float16), valid=np.ones(P.shape[1:], bool), h0=h0, origin=np.array([r0, c0]))
