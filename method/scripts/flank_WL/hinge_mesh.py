"""hinge_mesh.py HINGE.npz STATE.npz OUT_geom.npz [c0,c1] : hinge strip as a grid (rows = c, columns = arc length), from the section paths of hinge.py.
Each path is kept from 70 voxels before its lowest point (foot of the air wedge) to the limb anchor, then prolonged 90 voxels up the measured limb
(overlap for the placement). Columns: arc length counted from the limb end (non-mirrored view from the air side: limb on the left, W2 on the right)."""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
h = np.load(sys.argv[1]); st = np.load(sys.argv[2]); LA = st['A']; LS = st['S']; lc0, lc1, lb0, lb1 = map(int, st['grid']); f = np.load('keep/FV_frame.npz'); o, tr, tc, n = [f[k].astype(np.float64) for k in ('o', 'tr', 'tc', 'n')]
c0, c1 = map(int, sys.argv[4].split(',')) if len(sys.argv) > 4 else (-200, 300); cs = [int(c) for c in h['cs'] if c0 <= c < c1]; EXT = 90; PRE = 70
curves = {}
for c in cs:
    L = h['L%+05d' % c].astype(np.float64); E = h['E%+05d' % c]; k = int(np.argmin(L[:, 1])); arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
    k0 = int(np.searchsorted(arc, max(arc[k] - PRE, 0))); L = L[k0:]; E = E[k0:]
    # prolong along the limb: b from the anchor upwards
    row = c - lc0; b_end = int(round(L[-1, 1])); ext = []
    for b in range(b_end + 1, b_end + EXT + 1):
        j = b - lb0
        if 0 <= j < LS.shape[1] and LS[row, j]: ext.append((LA[row, j], b))
    if len(ext) > 10:
        ext = np.array(ext, np.float64); L = np.r_[L, ext]; E = np.r_[E, np.ones(len(ext), bool)]
    # light smoothing of the polyline, unit arc-length resampling, s = 0 at the limb end
    Ls = np.stack([ndi.gaussian_filter1d(L[:, 0], 2.0, mode='nearest'), ndi.gaussian_filter1d(L[:, 1], 2.0, mode='nearest')], 1)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Ls, axis=0), axis=1))]; s = np.arange(0, int(arc[-1])); rev = arc[-1] - s          # s from the limb end
    a = np.interp(rev, arc, Ls[:, 0]); b = np.interp(rev, arc, Ls[:, 1]); e = np.interp(rev, arc, E.astype(float)) > 0.5
    curves[c] = (a, b, e)
Wd = max(len(v[0]) for v in curves.values()); step = cs[1] - cs[0]; Hn = len(cs)
A = np.full((Hn, Wd), np.nan); B = np.full((Hn, Wd), np.nan); Ex = np.zeros((Hn, Wd), bool)
for i, c in enumerate(cs):
    a, b, e = curves[c]; A[i, :len(a)] = a; B[i, :len(a)] = b; Ex[i, :len(a)] = e
valid = np.isfinite(A)
# robust smoothing along c (median of 5 sections), where all are valid
def med(M):
    out = M.copy(); stk = np.stack([np.roll(M, k, 0) for k in (-2, -1, 0, 1, 2)]); ok = np.all(np.isfinite(stk), 0); out[ok] = np.median(stk, 0)[ok]; return out
A = med(A); B = med(B)
# upsample rows to 1 voxel in c
Hf = (Hn - 1) * step + 1; rowsf = np.arange(Hf) / step
def up(M):
    Mf = np.where(np.isfinite(M), M, 0); i0 = np.clip(np.floor(rowsf).astype(int), 0, Hn - 2); t = (rowsf - i0)[:, None]; return Mf[i0] * (1 - t) + Mf[i0 + 1] * t
Vf = (up(valid.astype(float)) > 0.999); Af = up(A); Bf = up(B); Ef = up(Ex.astype(float)) > 0.5; cc = (cs[0] + np.arange(Hf)).astype(np.float64)[:, None]
Q = o[:, None, None] + cc[None] * tc[:, None, None] + Af[None] * tr[:, None, None] + Bf[None] * n[:, None, None]
np.savez_compressed(sys.argv[3], Q=Q.astype(np.float32), valid=Vf, support=Ef & Vf, c0=cs[0])
print('hinge strip grid', Vf.shape, 'valid mm2 (grid px)', Vf.sum() * 9.362e-3 ** 2, 'exposed frac', float(Ef[Vf].mean()))
