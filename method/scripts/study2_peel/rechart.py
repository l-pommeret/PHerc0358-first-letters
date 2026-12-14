"""rechart.py S_geom.npz T_geom.npz OUT.npz y0,y1,x0,x1 [maxdist_px] : new chart re-centred on a peeled surface and linearly
extrapolated beyond its edge (local weighted plane fit of the height field), to follow the sheet where it leaves the old slab."""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
sg = np.load(sys.argv[1]); tg = np.load(sys.argv[2]); out = sys.argv[3]; y0, y1, x0, x1 = map(int, sys.argv[4].split(',')); maxd = float(sys.argv[5]) if len(sys.argv) > 5 else 500.0
half = 48; hs = sg['hs'].astype(np.float64) - half; S = sg['support']; V = tg['valid']
ds = 8; h8 = hs[::ds, ::ds]; S8 = S[::ds, ::ds].astype(np.float64); H8, W8 = h8.shape
yy, xx = np.meshgrid(np.arange(H8) / 100.0, np.arange(W8) / 100.0, indexing='ij'); sig = 18.0
G = lambda a: ndi.gaussian_filter(a, sig, mode='constant')
m0 = G(S8); mx = G(S8 * xx); my = G(S8 * yy); mxx = G(S8 * xx * xx); mxy = G(S8 * xx * yy); myy = G(S8 * yy * yy); mh = G(S8 * h8); mhx = G(S8 * h8 * xx); mhy = G(S8 * h8 * yy)
Sx = mx - xx * m0; Sy = my - yy * m0; Sxx = mxx - 2 * xx * mx + xx * xx * m0; Syy = myy - 2 * yy * my + yy * yy * m0; Sxy = mxy - xx * my - yy * mx + xx * yy * m0
Shx = mhx - xx * mh; Shy = mhy - yy * mh
A = np.stack([np.stack([m0, Sx, Sy], -1), np.stack([Sx, Sxx, Sxy], -1), np.stack([Sy, Sxy, Syy], -1)], -2); b = np.stack([mh, Shx, Shy], -1)
reg = 1e-9 * np.eye(3); ok = m0 > 1e-4
sol = np.zeros(b.shape); sol[ok] = np.linalg.solve(A[ok] + reg, b[ok][..., None])[..., 0]
a_lin = sol[..., 0]; a_const = np.where(ok, mh / np.maximum(m0, 1e-12), 0)
dist8 = ndi.distance_transform_edt(S8 < 0.5) * ds
# blend: linear extrapolation near the edge, limited growth; clamp slope effect to +-90 voxels from the local mean
hext = np.clip(a_lin, a_const - 90, a_const + 90)
hs_s = ndi.gaussian_filter(np.where(S8 > 0, h8, 0), 2.0) / np.maximum(ndi.gaussian_filter(S8, 2.0), 1e-6)
w = np.clip(ndi.gaussian_filter(S8, 3.0) * 1.5, 0, 1); h_new8 = w * hs_s + (1 - w) * hext
zoom = ndi.zoom(h_new8, ds, order=1)[:hs.shape[0], :hs.shape[1]]
pad = [(0, hs.shape[0] - zoom.shape[0]), (0, hs.shape[1] - zoom.shape[1])]; zoom = np.pad(zoom, pad, mode='edge')
dist = ndi.zoom(dist8, ds, order=1)[:hs.shape[0], :hs.shape[1]]; dist = np.pad(dist, pad, mode='edge')
valid2 = V & (dist <= maxd) & np.isfinite(zoom)
P = tg['P'][:, y0:y1, x0:x1].astype(np.float32); N = tg['N'][:, y0:y1, x0:x1].astype(np.float32); hh = zoom[y0:y1, x0:x1].astype(np.float32)
P2 = P - hh[None] * N
np.savez_compressed(out, P=P2, N=N.astype(np.float16), valid=valid2[y0:y1, x0:x1], hshift=hh, crop=np.array([y0, y1, x0, x1]), old_support=S[y0:y1, x0:x1])
print('rechart crop', (y0, y1, x0, x1), 'valid px', int(valid2[y0:y1, x0:x1].sum()), 'old support px in crop', int(S[y0:y1, x0:x1].sum()), 'hshift range', float(hh[valid2[y0:y1, x0:x1]].min()), float(hh[valid2[y0:y1, x0:x1]].max()))
