"""mosaic.py BASE_geom.npz L_chart.npz OUT_chart.npz : place a second flattened patch (L, e.g. the fold flank) into the frame of the
base flattened surface by a RIGID 2-D transform fitted on their common 3-D points, and build one chart (P, N, valid, src).
Priority: base where the base interface is measured (support closed by 12 px), else L where valid, else base where valid."""
import sys, os, numpy as np, cv2
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
b = np.load(sys.argv[1]); L = np.load(sys.argv[2]); out = sys.argv[3]
Qb = b['Q'].astype(np.float32); Vb = b['valid']; Sb = ndi.binary_closing(b['support'], iterations=12) & Vb; Nb = b['N'].astype(np.float32)
PL = L['P'].astype(np.float32); VL = L['valid']; NL = L['N'].astype(np.float32)
st = 3; ys, xs = np.nonzero(b['support'][::st, ::st]); tree = cKDTree(Qb[:, ::st, ::st][:, b['support'][::st, ::st]].T)
yl, xl = np.nonzero(VL[::6, ::6]); yl = yl * 6; xl = xl * 6; d, j = tree.query(PL[:, yl, xl].T); ok = d < 2.5
src = np.stack([xl[ok], yl[ok]], 1).astype(np.float64); dst = np.stack([xs[j[ok]] * st, ys[j[ok]] * st], 1).astype(np.float64); print('common points', len(src))
keep = np.ones(len(src), bool)
for it in range(6):
    ms, md = src[keep].mean(0), dst[keep].mean(0); U, S, Vt = np.linalg.svd((src[keep] - ms).T @ (dst[keep] - md)); R = (U @ Vt).T
    if np.linalg.det(R) < 0: print('WARNING: reflection needed, patches have opposite handedness'); Vt[-1] *= -1; R = (U @ Vt).T
    t = md - R @ ms; res = np.linalg.norm(src @ R.T + t - dst, axis=1); keep = res < max(3 * np.median(res[keep]), 4.0)
ang = np.degrees(np.arctan2(R[1, 0], R[0, 0])); print('rigid fit: rotation %.2f deg, inliers %d / %d, residual px median %.2f, p90 %.2f, max(inl) %.2f' % (ang, keep.sum(), len(keep), np.median(res[keep]), np.percentile(res[keep], 90), res[keep].max()))
# canvas = base frame extended to contain the transformed L
hL, wL = VL.shape; cor = np.array([[0, 0], [wL, 0], [0, hL], [wL, hL]], float) @ R.T + t
H, W = Vb.shape; x0 = int(min(0, np.floor(cor[:, 0].min()))); y0 = int(min(0, np.floor(cor[:, 1].min()))); x1 = int(max(W, np.ceil(cor[:, 0].max()))); y1 = int(max(H, np.ceil(cor[:, 1].max())))
Hc, Wc = y1 - y0, x1 - x0; print('canvas', Hc, Wc, 'base origin at', -y0, -x0)
P = np.zeros((3, Hc, Wc), np.float32); N = np.zeros((3, Hc, Wc), np.float32); srcmap = np.zeros((Hc, Wc), np.uint8)
yy, xx = np.meshgrid(np.arange(Hc, dtype=np.float32) + y0, np.arange(Wc, dtype=np.float32) + x0, indexing='ij')
Ri = R.T; lx = Ri[0, 0] * (xx - t[0]) + Ri[0, 1] * (yy - t[1]); ly = Ri[1, 0] * (xx - t[0]) + Ri[1, 1] * (yy - t[1])
inL = (lx >= 0) & (lx <= wL - 1) & (ly >= 0) & (ly <= hL - 1)
vL = np.zeros((Hc, Wc), bool); vL[inL] = ndi.map_coordinates(VL.astype(np.float32), [ly[inL], lx[inL]], order=1) > 0.999
bs = np.zeros((Hc, Wc), bool); bs[-y0:-y0 + H, -x0:-x0 + W] = Sb; bv = np.zeros((Hc, Wc), bool); bv[-y0:-y0 + H, -x0:-x0 + W] = Vb
useL = vL & ~bs; useB = (bs | bv) & ~useL
for k in range(3):
    P[k][-y0:-y0 + H, -x0:-x0 + W] = np.where(useB[-y0:-y0 + H, -x0:-x0 + W], Qb[k], 0); N[k][-y0:-y0 + H, -x0:-x0 + W] = np.where(useB[-y0:-y0 + H, -x0:-x0 + W], Nb[k], 0)
    P[k][useL] = ndi.map_coordinates(PL[k], [ly[useL], lx[useL]], order=1); N[k][useL] = ndi.map_coordinates(NL[k], [ly[useL], lx[useL]], order=1)
srcmap[useB] = 1; srcmap[useL] = 2; valid = useB | useL
nl = np.linalg.norm(N, axis=0); N /= np.maximum(nl, 1e-6); N[:, ~valid] = 0
ys, xs = np.nonzero(valid); a0, a1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
np.savez_compressed(out, P=P[:, a0:a1, c0:c1], N=N[:, a0:a1, c0:c1].astype(np.float16), valid=valid[a0:a1, c0:c1], src=srcmap[a0:a1, c0:c1], R=R, t=t, base_origin=np.array([-y0 - a0, -x0 - c0]), residual_px=np.array([np.median(res[keep]), np.percentile(res[keep], 90)]))
print('mosaic chart', (a1 - a0, c1 - c0), 'valid mm2 %.1f, of which from L %.1f' % (valid.sum() * 9.362e-3 ** 2, useL.sum() * 9.362e-3 ** 2))
