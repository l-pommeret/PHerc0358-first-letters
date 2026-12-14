"""transfer.py NAME : on the final flattened surface keep/NAME_geom.npz, by nearest 3-D point (< 6 voxels):
 src (1 = W5, 2 = flank, 3 = hinge strip) and bridge_kind from keep/NAME_U_geom.npz ; W5 chart coordinates (x5, y5) ; fold-frame coordinates (a, b, c) ;
 metric audit of the final chart (stretch of the 8-px cells, per source). Writes keep/NAME_labels.npz and private/NAME_audit.json."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
PO = '/workdir/pommeret/ink0306/prix_out/'; N = sys.argv[1]
g = np.load('keep/%s_geom.npz' % N); Q = g['Q'].astype(np.float32); V = g['valid']; S = g['support']; U = np.load('keep/%s_U_geom.npz' % N); Vu = U['valid']; oy, ox = map(int, U['w5_origin'])
st = 3; ys, xs = np.nonzero(Vu[::st, ::st]); tree = cKDTree(U['Q'][:, ::st, ::st][:, ys, xs].T)
yy, xx = np.nonzero(V); d, j = tree.query(Q[:, yy, xx].T, distance_upper_bound=6.0, workers=8); ok = np.isfinite(d)
src = np.zeros(V.shape, np.uint8); kind = np.zeros(V.shape, np.uint8); x5 = np.full(V.shape, np.nan, np.float32); y5 = np.full(V.shape, np.nan, np.float32)
uy = ys[j[ok]] * st; ux = xs[j[ok]] * st; src[yy[ok], xx[ok]] = U['src'][uy, ux]; kind[yy[ok], xx[ok]] = U['bridge_kind'][uy, ux]; x5[yy[ok], xx[ok]] = ux - ox; y5[yy[ok], xx[ok]] = uy - oy
f = np.load(PO + 'fable0358_avantbeta/keep/FV_frame.npz'); o, tr, tc, n = [f[k].astype(np.float64) for k in ('o', 'tr', 'tc', 'n')]
P = Q.transpose(1, 2, 0).astype(np.float64) - o; abc = np.stack([P @ tr, P @ n, P @ tc]).astype(np.float32); abc[:, ~V] = np.nan
np.savez_compressed('keep/%s_labels.npz' % N, src=src, kind=kind, x5=x5, y5=y5, abc=abc)
# audit
s8 = 8; Qs = np.stack([ndi.gaussian_filter(Q[i], 2.0) for i in range(3)])
dr = np.linalg.norm(Qs[:, s8:, :] - Qs[:, :-s8, :], axis=0)[::s8, ::s8] / s8; dc = np.linalg.norm(Qs[:, :, s8:] - Qs[:, :, :-s8], axis=0)[::s8, ::s8] / s8
vr = (V[s8:, :] & V[:-s8, :])[::s8, ::s8]; vc = (V[:, s8:] & V[:, :-s8])[::s8, ::s8]; hh = min(dr.shape[0], dc.shape[0]); ww = min(dr.shape[1], dc.shape[1])
dr, dc, vq = dr[:hh, :ww], dc[:hh, :ww], (vr[:hh, :ww] & vc[:hh, :ww]); bad20 = (np.abs(dr - 1) > .2) | (np.abs(dc - 1) > .2); bad10 = (np.abs(dr - 1) > .1) | (np.abs(dc - 1) > .1)
sq = S[::s8, ::s8][:hh, :ww] & vq; sr = src[::s8, ::s8][:hh, :ww]; rep = dict(name=N, chart=list(V.shape), valid_mm2=float(V.sum() * 9.362e-3 ** 2), measured_mm2=float(S.sum() * 9.362e-3 ** 2))
for lab, m in [('all', vq), ('measured', sq), ('W5', vq & (sr == 1)), ('W5_measured', sq & (sr == 1)), ('flank', vq & (sr == 2)), ('flank_measured', sq & (sr == 2)), ('hinge_strip', vq & (sr == 3))]:
    if m.sum(): rep[lab] = dict(mm2=float(m.sum() * (s8 * 9.362e-3) ** 2), beyond20=float(bad20[m].mean()), beyond10=float(bad10[m].mean()), rows_q5_50_95=[float(v) for v in np.percentile(dr[m], [5, 50, 95])], cols_q5_50_95=[float(v) for v in np.percentile(dc[m], [5, 50, 95])])
os.makedirs('private', exist_ok=True); json.dump(rep, open('private/%s_audit.json' % N, 'w'), indent=1); print(json.dumps(rep, indent=1))
np.save('keep/%s_bad20.npy' % N, bad20 & vq)
