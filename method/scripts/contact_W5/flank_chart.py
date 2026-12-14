"""flank_chart.py GROW.npz OUT_chart.npz : planar-type guide chart for the fold flank (the wall left of the hinge).
The flank is single-valued over the plane (n, tc) of the fold frame: a = f(b, off) with a along tr. Guide = smoothed, slightly
extended height field of the flank nodes (base surface + 3D-grown exposed-face nodes whose normal is close to +tr).
Chart axes: x = b_max - b (so that moving right goes up the wall towards the hinge and the flat panel), y = off (downwards)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
z = np.load(sys.argv[1]); out = sys.argv[2]; f = np.load('keep/frame0.npz'); o, tr, tc, n = f['o'], f['tr'], f['tc'], f['n']
V = z['valid']; Q = z['Q'][:, V].T.astype(np.float64); N = z['N'].astype(np.float32)[:, V].T
flank = (N @ tr) > float(os.environ.get('FLANK_COS', 0.5))
d = Q[flank] - o; a = d @ tr; b = d @ n; off = d @ tc
print('flank nodes', int(flank.sum()), 'b range', b.min().round(0), b.max().round(0), 'off range', off.min().round(0), off.max().round(0), 'a range', a.min().round(0), a.max().round(0))
M = 80; b0, b1 = int(b.min()) - M, int(b.max()) + M; f0, f1 = int(off.min()) - M, int(off.max()) + M; cs = 4
Hc, Wc = (f1 - f0) // cs + 1, (b1 - b0) // cs + 1
iy = ((off - f0) / cs).round().astype(int); ix = ((b1 - b) / cs).round().astype(int)
acc = np.zeros((Hc, Wc)); cnt = np.zeros((Hc, Wc)); np.add.at(acc, (iy, ix), a); np.add.at(cnt, (iy, ix), 1)
K = cnt > 0; A = np.where(K, acc / np.maximum(cnt, 1), 0)
# keep the main connected flank sheet (largest component after a small closing), reject isolated bits
lab, nl = ndi.label(ndi.binary_closing(K, iterations=3)); sizes = ndi.sum(K, lab, np.arange(1, nl + 1)); K &= (lab == (1 + int(np.argmax(sizes))))
def nconv(sig):
    w = ndi.gaussian_filter(K.astype(np.float32), sig); return ndi.gaussian_filter(np.where(K, A, 0).astype(np.float32), sig) / np.maximum(w, 1e-6), w
a4, w4 = nconv(3.0); a12, w12 = nconv(10.0); G = np.where(w4 > 0.25, a4, a12); dist = ndi.distance_transform_edt(~K); valid = (dist <= 16) & (w12 > 0.02)
G = ndi.gaussian_filter(np.where(valid, G, ndi.gaussian_filter(G, 6)), 1.5)
H, W = (Hc - 1) * cs + 1, (Wc - 1) * cs + 1; yy, xx = np.meshgrid(np.arange(H, dtype=np.float32) / cs, np.arange(W, dtype=np.float32) / cs, indexing='ij')
idx = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True); Gf = G[idx[0], idx[1]]
Au = ndi.map_coordinates(Gf, [yy, xx], order=1); Vu = ndi.map_coordinates(valid.astype(np.float32), [yy, xx], order=1) > 0.999
OFF = f0 + np.arange(H, dtype=np.float32)[:, None]; B = b1 - np.arange(W, dtype=np.float32)[None, :]
P = (o[:, None, None] + OFF[None] * tc[:, None, None] + B[None] * n[:, None, None] + Au[None] * tr[:, None, None]).astype(np.float32)
Ps = np.stack([ndi.gaussian_filter(P[k], 6) for k in range(3)]); dr = np.stack([ndi.sobel(Ps[k], 0) / 8 for k in range(3)]); dc = np.stack([ndi.sobel(Ps[k], 1) / 8 for k in range(3)])
Nn = np.cross(dr[::-1], dc[::-1], axisa=0, axisb=0, axisc=0)[::-1]; Nn /= np.maximum(np.linalg.norm(Nn, axis=0), 1e-8)
if np.median((Nn * tr[:, None, None].astype(np.float32)).sum(0)[Vu]) < 0: Nn = -Nn      # +N = air side = +tr on the flank
Nn[:, ~Vu] = 0
cr = np.cross(dc[::-1], dr[::-1], axisa=0, axisb=0, axisc=0)[::-1]; print('handedness frac<0:', float(((cr * Nn).sum(0)[Vu] < 0).mean()))
np.savez_compressed(out, P=P, N=Nn.astype(np.float16), valid=Vu, f0=f0, b1=b1)
print('flank chart', P.shape, 'valid px', int(Vu.sum()), 'mm2', Vu.sum() * 9.362e-3 ** 2, '| measured node cells', int(K.sum()), 'mm2', K.sum() * (cs * 9.362e-3) ** 2)
