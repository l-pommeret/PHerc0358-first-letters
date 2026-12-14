#!/usr/bin/env python3
"""under_stack.py THICK.npy GEOM(P0).npz OUT_PREFIX [--maxgap 8] : stack centred on the UNDERSIDE of the lamella lying above the written face
(the surface that faces it across the gap), depth axis flipped so that the index still increases into the material (here: upwards, into the
neighbouring lamella). Lateral frame unchanged (same pixel = same place of the written face). Only where the gap is <= maxgap voxels."""
import sys, os, argparse
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import ndimage as ndi
ap = argparse.ArgumentParser(); ap.add_argument('thick'); ap.add_argument('geom'); ap.add_argument('out'); ap.add_argument('--maxgap', type=int, default=8); a = ap.parse_args()
st = np.load(a.thick, mmap_mode='r'); D, H, W = st.shape; C = D // 2; g = np.load(a.geom); valid = g['valid']; sup = g['support']; gapw = g['gapw']; dmin = g['dmin'].astype(np.float32); hs0 = g['hs']
UP, DN = 34, 16; A = np.array(st[C - UP:C + DN + 1]); n = A.shape[0]; z0 = UP
G = np.empty(A.shape, np.float32)
for i in range(n): G[i] = ndi.gaussian_filter(A[i].astype(np.float32), 1.2)
m = valid & sup & (gapw >= 1) & (gapw <= a.maxgap) & np.isfinite(dmin)
di = np.where(m, dmin, 0).astype(np.int64); u = np.full((H, W), np.nan, np.float32)
gmin = np.take_along_axis(G, (z0 + di)[None], 0)[0]; amax = np.max(np.stack([np.take_along_axis(G, np.clip(z0 + di - s, 0, n - 1)[None], 0)[0] for s in range(1, 10)]), 0)
L = np.where(gmin < 85, 100.0, 0.5 * (gmin + amax)); prev = gmin
for s in range(1, 12):                       # going up from the gap minimum: first rising crossing of L = underside of the neighbouring lamella
    cur = np.take_along_axis(G, np.clip(z0 + di - s, 0, n - 1)[None], 0)[0]
    c = m & np.isnan(u) & (prev < L) & (cur >= L); u[c] = (di - (s - 1) - (L - prev) / np.maximum(cur - prev, 1e-3))[c]; prev = cur
ok = np.isfinite(u)
def nconv(x, mk, sig):
    a_ = ndi.gaussian_filter(np.where(mk, x, 0).astype(np.float32), sig); b_ = ndi.gaussian_filter(mk.astype(np.float32), sig); return a_ / np.maximum(b_, 1e-6), b_
um = np.where(ok, ndi.median_filter(np.where(ok, u, 0), 3), 0); u4, w4 = nconv(um, ok, 4.0); u16, w16 = nconv(um, ok, 16.0)
us = np.where(w4 > 0.3, u4, np.where(w16 > 0.05, u16, np.nan)); vv = valid & np.isfinite(us) & (w16 > 0.3)
us = np.where(vv, us, 0).astype(np.float32)
print('underside found frac of valid %.3f' % (ok[valid].mean()), 'stack valid frac %.3f' % (vv[valid].mean()), 'distance to written face (voxels) quantiles', np.percentile((hs0 - us)[vv], [5, 50, 95]).round(1), flush=True)
out = np.empty((25, H, W), np.uint8)
for j in range(25):                          # plane j : d = us - (j - 12)  (j increasing = upwards = into the neighbouring lamella)
    pos = np.clip(us - (j - 12) + z0, 0, n - 1.001); k0 = np.floor(pos).astype(np.int64); f = (pos - k0).astype(np.float32)
    v = np.take_along_axis(A, k0[None], 0)[0] * (1 - f) + np.take_along_axis(A, (k0 + 1)[None], 0)[0] * f; out[j] = np.clip(v + .5, 1, 255)
out[:, ~vv] = 0; np.save(a.out + '_stack.npy', out)
np.savez_compressed(a.out + '_geom.npz', valid=vv, us=us, support=ok & vv)
print('UNDER_DONE', a.out, flush=True)
