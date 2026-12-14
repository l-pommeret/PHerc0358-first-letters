"""guide_from_grow.py GROW.npz BASE_geom.npz OUT_chart.npz : new guide chart on the grid of the base flat chart (padded): base surface where
measured, 3D-grown exposed-face nodes elsewhere (filtered for metric consistency), smoothed and extended by a small margin.
The guide only has to stay within the slab half-thickness of the sheet; the surface itself is re-peeled in the slab."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
z = np.load(sys.argv[1]); b = np.load(sys.argv[2]); out = sys.argv[3]
st = int(z['step']); pad = int(z['pad']); V = z['valid']; init = z['init']; Qg = z['Q'].astype(np.float32); H, W = V.shape
new = V & ~init
# metric consistency of grown nodes: distance to the grid neighbours must be 0.6..1.6 x step
good = np.ones((H, W), bool)
for dy, dx in ((0, 1), (1, 0)):
    d = np.linalg.norm(Qg - np.roll(Qg, (-dy, -dx), axis=(1, 2)), axis=0); both = V & np.roll(V, (-dy, -dx), axis=(0, 1)); badp = both & ((d < 0.6 * st) | (d > 1.6 * st))
    good &= ~badp; good &= ~np.roll(badp, (dy, dx), axis=(0, 1))
dens = ndi.uniform_filter(V.astype(np.float32), 5); newc = new & good & (dens >= 0.5)
Sb = np.pad(ndi.binary_erosion(b['support'], iterations=2)[::st, ::st] & b['valid'][::st, ::st], pad); Vb = np.pad(b['valid'][::st, ::st], pad)
Qb = np.pad(b['Q'][:, ::st, ::st].astype(np.float32), ((0, 0), (pad, pad), (pad, pad)))
lab, nl = ndi.label(newc | Sb, structure=np.ones((3, 3))); sizes = ndi.sum(np.ones_like(lab), lab, np.arange(1, nl + 1)); big = np.zeros(nl + 1, bool); big[1:] = sizes >= 400; newc &= big[lab]
print('grown nodes kept for the guide', int(newc.sum()), 'of', int(new.sum()), 'mm2', newc.sum() * (st * 9.362e-3) ** 2)
# base interpolated/margin nodes are dropped near grown nodes (the margin may leave the sheet at the fold)
near_new = ndi.distance_transform_edt(~(newc & ~Vb)) <= 10
K = newc | Sb | (Vb & ~near_new); Q = np.where((newc & ~Sb)[None], Qg, Qb)
def nconv(mask, sig):
    w = ndi.gaussian_filter(mask.astype(np.float32), sig); return np.stack([ndi.gaussian_filter(np.where(mask, Q[k], 0), sig) for k in range(3)]) / np.maximum(w, 1e-6), w
q3, w3 = nconv(K, 3.0); q8, w8 = nconv(K, 8.0)
dist = ndi.distance_transform_edt(~K); ext = (dist <= 14) & (w8 > 0.03)
G = np.where((w3 > 0.3)[None], q3, q8); valid = K | ext
ys, xs = np.nonzero(valid); y0, y1, x0, x1 = max(ys.min() - 2, 0), min(ys.max() + 3, H), max(xs.min() - 2, 0), min(xs.max() + 3, W); G = G[:, y0:y1, x0:x1]; valid = valid[y0:y1, x0:x1]
h, w = valid.shape; yy, xx = np.meshgrid(np.arange((h - 1) * st + 1, dtype=np.float32) / st, np.arange((w - 1) * st + 1, dtype=np.float32) / st, indexing='ij')
idx = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True); Gf = G[:, idx[0], idx[1]]
P = np.stack([ndi.map_coordinates(Gf[k], [yy, xx], order=1) for k in range(3)]); Vu = ndi.map_coordinates(valid.astype(np.float32), [yy, xx], order=1) > 0.999
Ps = np.stack([ndi.gaussian_filter(P[k], 6) for k in range(3)]); dr = np.stack([ndi.sobel(Ps[k], 0) / 8 for k in range(3)]); dc = np.stack([ndi.sobel(Ps[k], 1) / 8 for k in range(3)])
N = np.cross(dr[::-1], dc[::-1], axisa=0, axisb=0, axisc=0)[::-1]; N /= np.maximum(np.linalg.norm(N, axis=0), 1e-8)
sub = (slice(None, None, 16), slice(None, None, 16)); vf = b['valid'][sub]; tree = cKDTree(b['Q'][(slice(None),) + sub][:, vf].T); nf = b['N'].astype(np.float32)[(slice(None),) + sub][:, vf].T
yy_, xx_ = np.nonzero(Vu[::40, ::40]); d, j = tree.query(P[:, ::40, ::40][:, yy_, xx_].T); near = d < 12; dots = (N[:, ::40, ::40][:, yy_, xx_].T[near] * nf[j[near]]).sum(1)
print('median dot with base normal', float(np.median(dots)))
if np.median(dots) < 0: N = -N
N[:, ~Vu] = 0
ls = np.linalg.norm(dc, axis=0)[Vu]; lo = np.linalg.norm(dr, axis=0)[Vu]; print('guide metric along x pct', np.percentile(ls, [1, 5, 50, 95, 99]).round(2), 'along y', np.percentile(lo, [1, 5, 50, 95, 99]).round(2))
np.savez_compressed(out, P=P.astype(np.float32), N=N.astype(np.float16), valid=Vu, origin_nodes=np.array([y0, x0]), step=st, pad=pad)
print('guide chart', P.shape, 'valid px', int(Vu.sum()), 'mm2', Vu.sum() * 9.362e-3 ** 2)
