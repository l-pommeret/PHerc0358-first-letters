"""alignrot.py CHART.npz REF_geom.npz : rigid 2-D fit between the pixel coordinates of a chart (P) and those of a reference flattened surface (Q, support)
through their common 3-D points ; prints the rotation to give to tifxyz2chart.py (--rot) so that the chart has the orientation of the reference."""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy.spatial import cKDTree
c = np.load(sys.argv[1]); r = np.load(sys.argv[2]); P = c['P'] if 'P' in c.files else c['Q']; V = c['valid']; Q = r['Q']; S = r['support']
st = 4; ys, xs = np.nonzero(V[::st, ::st]); tree = cKDTree(P[:, ::st, ::st][:, V[::st, ::st]].T)
yr, xr = np.nonzero(S[::12, ::12]); yr *= 12; xr *= 12; d, j = tree.query(Q[:, yr, xr].T); ok = d < 2.5
src = np.stack([xs[j[ok]] * st, ys[j[ok]] * st], 1).astype(np.float64); dst = np.stack([xr[ok], yr[ok]], 1).astype(np.float64); keep = np.ones(len(src), bool)
for it in range(6):
    ms, md = src[keep].mean(0), dst[keep].mean(0); U, S_, Vt = np.linalg.svd((src[keep] - ms).T @ (dst[keep] - md)); R = (U @ Vt).T
    if np.linalg.det(R) < 0: Vt[-1] *= -1; R = (U @ Vt).T; print('WARNING reflection')
    t = md - R @ ms; res = np.linalg.norm(src @ R.T + t - dst, axis=1); keep = res < max(3 * np.median(res[keep]), 4.0)
ang = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
print('common', int(ok.sum()), 'inliers', int(keep.sum()), 'rotation chart->ref (deg, image coords) %.3f' % ang, 'residual px median %.2f p90 %.2f p99 %.2f' % (np.median(res), np.percentile(res, 90), np.percentile(res, 99)))
print('ROT', -ang)
if len(sys.argv) > 3: np.savez(sys.argv[3], R=R, t=t)
