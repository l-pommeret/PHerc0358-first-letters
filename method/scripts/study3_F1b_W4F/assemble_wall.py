"""assemble_wall.py TRACES.npz OUT_PREFIX [u0,u1=-250,1750] : surface of the F1 sheet through the left fold from independent section traces.
Arc length anchored on the F1 abscissa (u = 900 - x_F1). A trace point is kept only if it agrees (<= 6 px) with the median of the traces of the
neighbouring sections (+-6 sections = +-24 voxels) at the same arc length: independent sections must tell the same surface. Gaps <= 40 voxels
along v are interpolated, the rest stays invalid. Output: chart (P, N, valid) with image orientation of F1 (columns = -u)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flib import *
from scipy import ndimage as ndi
z = np.load(sys.argv[1]); out = sys.argv[2]; u0, u1 = map(int, (sys.argv[3] if len(sys.argv) > 3 else '-250,1750').split(',')); p0, d, n, c = (z[k].astype(np.float64) for k in ('p0', 'd', 'n', 'c'))
vs = sorted(int(k[1:]) for k in z.files if k.startswith('c') and k != 'c'); vstep = int(np.median(np.diff(vs))); vmin, vmax = vs[0], vs[-1]; nv = (vmax - vmin) // vstep + 1; U = u1 - u0
S = np.full((nv, U), np.nan, np.float32); T = np.full((nv, U), np.nan, np.float32); F = np.zeros((nv, U), bool); ug = np.arange(u0, u1, dtype=np.float64); nanch = 0
for v in vs:
    pts = z[f'c{v:+05d}'].astype(np.float64); mt = z[f'm{v:+05d}']
    if not np.isfinite(mt[0]) or len(pts) < 60: continue
    xs = ndi.gaussian_filter1d(pts[:, 0], 3, mode='nearest'); ts = ndi.gaussian_filter1d(pts[:, 1], 3, mode='nearest'); L = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(ts)))] + mt[0]
    m = (ug >= L[0]) & (ug <= L[-1]); i = (v - vmin) // vstep; S[i, m] = np.interp(ug[m], L, xs); T[i, m] = np.interp(ug[m], L, ts); F[i, m] = np.interp(ug[m], L, pts[:, 2]) > 0.5; nanch += 1
print('sections', len(vs), 'anchored and used', nanch, 'raw coverage', np.isfinite(S).mean().round(3))
# consistency with neighbouring sections
def nanmed(A, w):
    pad = np.pad(A, ((w, w), (0, 0)), constant_values=np.nan); st = np.stack([pad[k:k + A.shape[0]] for k in range(2 * w + 1) if k != w]); cnt = np.isfinite(st).sum(0)
    with np.errstate(all='ignore'): md = np.nanmedian(st, 0)
    return md, cnt
for it in range(2):
    ms, cnt = nanmed(S, 6); mtt, _ = nanmed(T, 6); bad = np.isfinite(S) & ((cnt < 4) | (np.hypot(S - ms, T - mtt) > 6.0)); S[bad] = np.nan; T[bad] = np.nan; F[bad] = False
    print('pass', it, 'rejected', int(bad.sum()), 'coverage', np.isfinite(S).mean().round(3))
ok = np.isfinite(S)
# interpolate along v over gaps <= 10 sections, then upsample to 1 voxel
rows = np.arange(vmin, vmax + 1, dtype=np.float64); H = len(rows); Sf = np.full((H, U), np.nan, np.float32); Tf = np.full((H, U), np.nan, np.float32); Ff = np.zeros((H, U), bool); vsec = vmin + vstep * np.arange(nv)
for j in range(U):
    k = np.nonzero(ok[:, j])[0]
    if len(k) < 2: continue
    gaps = np.diff(k); seg_start = 0
    for e in list(np.nonzero(gaps > 10)[0]) + [len(k) - 1]:
        kk = k[seg_start:e + 1]; seg_start = e + 1
        if len(kk) < 2: continue
        m = (rows >= vsec[kk[0]]) & (rows <= vsec[kk[-1]]); Sf[m, j] = np.interp(rows[m], vsec[kk], S[kk, j]); Tf[m, j] = np.interp(rows[m], vsec[kk], T[kk, j]); Ff[m, j] = np.interp(rows[m], vsec[kk], F[kk, j].astype(float)) > 0.5
valid = np.isfinite(Sf); valid = ndi.binary_opening(valid, iterations=3); lab, nl = ndi.label(valid); 
if nl > 1:
    sizes = ndi.sum(valid, lab, range(1, nl + 1)); valid = np.isin(lab, [i + 1 for i, s_ in enumerate(sizes) if s_ > 20000])
Ss = nconv(np.nan_to_num(Sf), valid, 3.0); Ts = nconv(np.nan_to_num(Tf), valid, 3.0)
X = p0[:, None, None] + c[:, None, None] * rows[None, :, None] + d[:, None, None] * Ss[None] - n[:, None, None] * Ts[None]
Xu = np.gradient(X, axis=2); Xv = np.gradient(X, axis=1); lu = np.linalg.norm(Xu, axis=0); lv = np.linalg.norm(Xv, axis=0); cosang = (Xu * Xv).sum(0) / np.maximum(lu * lv, 1e-9)
tx = np.gradient(Ss, axis=1); ty = np.gradient(Ts, axis=1); nr = np.maximum(np.hypot(tx, ty), 1e-9); ain = d[:, None, None] * (ty / nr)[None] - n[:, None, None] * (-tx / nr)[None]
Nn = np.cross(Xu.transpose(1, 2, 0), Xv.transpose(1, 2, 0)).transpose(2, 0, 1); Nn /= np.maximum(np.linalg.norm(Nn, axis=0), 1e-9); sg = np.sign((Nn * ain).sum(0)); Nn *= np.where(sg == 0, 1, sg)[None]
ve = erode(valid, 6)
print('chart', (H, U), 'valid mm2', valid.sum() * 9.362e-3 ** 2, 'of which interface found', (Ff & valid).sum() * 9.362e-3 ** 2)
for nm, (a_, b_) in {'F1 window part (u<390)': (0, 390 - u0), 'fold, F1 outside window (u 390-750)': (390 - u0, 750 - u0), 'wall beyond F1 (u>=750)': (750 - u0, U)}.items():
    m = ve[:, a_:b_]
    if m.sum() < 1000: print(nm, 'no valid area'); continue
    print(f'{nm}: valid {m.sum() * 9.362e-3 ** 2:.1f} mm2 ; |X_u| q5/50/95 {np.percentile(lu[:, a_:b_][m], [5, 50, 95]).round(3)} ; |X_v| {np.percentile(lv[:, a_:b_][m], [5, 50, 95]).round(3)} ; shear deg {np.degrees(np.arcsin(np.clip(np.percentile(cosang[:, a_:b_][m], [5, 50, 95]), -1, 1))).round(1)}')
print('valid mm2 by band of v (rows) for u>=750:', {int(rows[r0]): round(float(valid[r0:r0 + 200, 750 - u0:].sum() * 9.362e-3 ** 2), 1) for r0 in range(0, H, 200)})
P = X[:, :, ::-1].astype(np.float32); N3 = Nn[:, :, ::-1].astype(np.float16)
np.savez_compressed(out + '_chart.npz', P=P, N=N3, valid=valid[:, ::-1], found=(Ff & valid)[:, ::-1], u0=u0, u1=u1, vmin=vmin, vmax=vmax, lu=lu[:, ::-1].astype(np.float16), lv=lv[:, ::-1].astype(np.float16), p0=p0, d=d, n=n, c=c)
cv2.imwrite(out + '_valid.png', (valid[:, ::-1] * 160 + (Ff & valid)[:, ::-1] * 95).astype(np.uint8)); print('saved', out + '_chart.npz')
