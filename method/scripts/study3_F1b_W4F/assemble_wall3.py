"""assemble_wall2.py TRACES.npz OUT_PREFIX [u0,u1=-250,1750] [minlen=700] [minfound=0.7] [reach=40] : reference chart of the F1 sheet through the left
fold: every row v takes the curve of the nearest well-traced section (within `reach` voxels), arc length anchored on the F1 abscissa
(u = 900 - x_F1), light smoothing along v. Reference only: each pixel is then snapped to the measured air->papyrus interface (snap_flat.py)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flib import *
from scipy import ndimage as ndi
z = np.load(sys.argv[1]); out = sys.argv[2]; u0, u1 = map(int, (sys.argv[3] if len(sys.argv) > 3 else '-250,1750').split(',')); minlen = float(sys.argv[4]) if len(sys.argv) > 4 else 700.; minf = float(sys.argv[5]) if len(sys.argv) > 5 else .7; reach = int(sys.argv[6]) if len(sys.argv) > 6 else 40
p0, d, n, c = (z[k].astype(np.float64) for k in ('p0', 'd', 'n', 'c')); vs = sorted(int(k[1:]) for k in z.files if k.startswith('c') and k != 'c'); U = u1 - u0; ug = np.arange(u0, u1, dtype=np.float64)
good = {}
for v in vs:
    pts = z[f'c{v:+05d}'].astype(np.float64); mt = z[f'm{v:+05d}']
    if not np.isfinite(mt[0]) or mt[2] < minlen or mt[3] < minf: continue
    xs = ndi.gaussian_filter1d(pts[:, 0], 4, mode='nearest'); ts = ndi.gaussian_filter1d(pts[:, 1], 4, mode='nearest'); L = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(ts)))] + mt[0]
    m = (ug >= L[0]) & (ug <= L[-1]); S = np.full(U, np.nan, np.float32); T = np.full(U, np.nan, np.float32); F = np.zeros(U, bool)
    S[m] = np.interp(ug[m], L, xs); T[m] = np.interp(ug[m], L, ts); F[m] = np.interp(ug[m], L, pts[:, 2]) > .5; good[v] = (S, T, F)
gv = np.array(sorted(good)); print('well-traced sections', len(gv), 'of', len(vs), '; v range', gv.min(), gv.max())
vmin, vmax = int(gv.min()) - reach, int(gv.max()) + reach; rows = np.arange(vmin, vmax + 1); H = len(rows); Sf = np.full((H, U), np.nan, np.float32); Tf = np.full((H, U), np.nan, np.float32); Ff = np.zeros((H, U), bool); src = np.zeros(H, int)
for i, v in enumerate(rows):
    j = np.argmin(np.abs(gv - v))
    if abs(gv[j] - v) > reach: continue
    src[i] = gv[j]; lo_ = gv[gv <= v]; hi_ = gv[gv >= v]
    if len(lo_) and len(hi_) and hi_[0] > lo_[-1] and hi_[0] - lo_[-1] <= 2 * reach:
        a_, b_ = int(lo_[-1]), int(hi_[0]); w = (v - a_) / (b_ - a_); Sa, Ta, Fa = good[a_]; Sb, Tb, Fb = good[b_]
        Sf[i] = (1 - w) * Sa + w * Sb; Tf[i] = (1 - w) * Ta + w * Tb; Ff[i] = Fa & Fb
    else: Sf[i], Tf[i], Ff[i] = good[int(gv[j])]
valid = np.isfinite(Sf); valid = ndi.binary_opening(valid, structure=np.ones((9, 9), bool))
Ss = nconv(np.nan_to_num(Sf), valid, 1.0); Ts = nconv(np.nan_to_num(Tf), valid, 1.0)
k = cv2.getGaussianKernel(25, 4.0).astype(np.float32)
def smv(a): return cv2.sepFilter2D(np.where(valid, a, 0).astype(np.float32), -1, np.ones((1, 1), np.float32), k) / np.maximum(cv2.sepFilter2D(valid.astype(np.float32), -1, np.ones((1, 1), np.float32), k), 1e-4)
Ss = smv(Ss); Ts = smv(Ts)
X = p0[:, None, None] + c[:, None, None] * rows[None, :, None].astype(np.float64) + d[:, None, None] * Ss[None] - n[:, None, None] * Ts[None]
tx = np.gradient(Ss, axis=1); ty = np.gradient(Ts, axis=1); nr = np.maximum(np.hypot(tx, ty), 1e-9); ain = d[:, None, None] * (ty / nr)[None] - n[:, None, None] * (-tx / nr)[None]
k2 = cv2.getGaussianKernel(97, 16.0).astype(np.float32); Xs = np.stack([cv2.sepFilter2D(np.where(valid, X[i], 0).astype(np.float32), -1, np.ones((1, 1), np.float32), k2) / np.maximum(cv2.sepFilter2D(valid.astype(np.float32), -1, np.ones((1, 1), np.float32), k2), 1e-4) for i in range(3)])
Xu = np.gradient(Xs, axis=2); Xv = np.gradient(Xs, axis=1); Nn = np.cross(Xu.transpose(1, 2, 0), Xv.transpose(1, 2, 0)).transpose(2, 0, 1); Nn /= np.maximum(np.linalg.norm(Nn, axis=0), 1e-9); sg = np.sign((Nn * ain).sum(0)); Nn *= np.where(sg == 0, 1, sg)[None]
ang = np.degrees(np.arccos(np.clip((Nn * ain).sum(0), -1, 1))); bad = (ang > 60) | ~np.isfinite(ang); Nn = np.where(bad[None], ain, Nn)
lu = np.linalg.norm(np.gradient(X, axis=2), axis=0); lv = np.linalg.norm(Xv, axis=0); ve = erode(valid, 8)
print('chart', (H, U), 'valid mm2', valid.sum() * 9.362e-3 ** 2, 'interface found on traces mm2', (Ff & valid).sum() * 9.362e-3 ** 2)
for nm, (a_, b_) in {'F1 window part (u<390)': (0, 390 - u0), 'fold, F1 outside window (u 390-750)': (390 - u0, 750 - u0), 'wall beyond F1 (u>=750)': (750 - u0, U)}.items():
    m = ve[:, a_:b_]
    if m.sum() < 1000: print(nm, 'no valid area'); continue
    print(f'{nm}: valid {m.sum() * 9.362e-3 ** 2:.1f} mm2 ; |X_u| q5/50/95 {np.percentile(lu[:, a_:b_][m], [5, 50, 95]).round(3)} ; |X_v| (smoothed) {np.percentile(lv[:, a_:b_][m], [5, 50, 95]).round(3)} ; angle normal / section plane q50/95 {np.percentile(ang[:, a_:b_][m], [50, 95]).round(1)}')
print('wall (u>=750) valid mm2 by 200-voxel band of v:', {int(rows[r0]): round(float(valid[r0:r0 + 200, 750 - u0:].sum() * 9.362e-3 ** 2), 1) for r0 in range(0, H, 200)})
np.savez_compressed(out + '_chart.npz', P=X[:, :, ::-1].astype(np.float32), N=Nn[:, :, ::-1].astype(np.float16), valid=valid[:, ::-1], found=(Ff & valid)[:, ::-1], u0=u0, u1=u1, vmin=vmin, vmax=vmax, src=src, lv=lv[:, ::-1].astype(np.float16), p0=p0, d=d, n=n, c=c)
cv2.imwrite(out + '_valid.png', (valid[:, ::-1] * 160 + (Ff & valid)[:, ::-1] * 95).astype(np.uint8)); print('saved', out + '_chart.npz')
