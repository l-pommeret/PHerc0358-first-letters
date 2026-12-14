"""mkchart.py STATE.npz OUT_chart.npz [--fill 24] [--crop] : rendering chart (P, N, valid at 1 px/voxel) from a grow state (or a merged canvas).
Holes smaller than `fill` px across are filled by interpolation of the 3-D coordinates (the CT is read there; nothing is drawn).
N = unit normal on the air side.  Also writes cls / it / win so that every pixel keeps its origin."""
from lib import *
import argparse
ap = argparse.ArgumentParser(); ap.add_argument('state'); ap.add_argument('out'); ap.add_argument('--fill', type=int, default=24); ap.add_argument('--smooth', type=float, default=3.0); a = ap.parse_args()
s = np.load(a.state); P = s['P'].astype(np.float32); S = s['S']; sgn = float(s['sgn']); H, W = S.shape
# fill small holes
closed = ndi.binary_closing(S, structure=np.ones((3, 3), bool), iterations=a.fill // 2) & ndi.binary_fill_holes(ndi.binary_dilation(S, iterations=2)) if a.fill else S
closed |= S; hole = closed & ~S
w = ndi.gaussian_filter(S.astype(np.float32), 4.0); Pf = P.copy()
for c in range(3):
    g = ndi.gaussian_filter(np.where(S, P[c] - np.nanmean(P[c]), 0), 4.0) / np.maximum(w, 1e-4) + np.nanmean(P[c]); Pf[c][hole] = g[hole]
ok = hole & (w > 0.05); V = S | ok; Pf[:, ~V] = np.nan
if a.smooth > 0:        # the followed part is a node-by-node measurement: smooth its positions (as the reading chains of the earlier studies did), the old chart keeps its own
    newp = V & ((s['it'] > 0) | ok); ws = ndi.gaussian_filter(V.astype(np.float32), a.smooth)
    for c in range(3):
        m0 = np.nanmean(P[c]); g = ndi.gaussian_filter(np.where(V, Pf[c] - m0, 0), a.smooth) / np.maximum(ws, 1e-4) + m0; Pf[c][newp] = g[newp]
# normals from a lightly smoothed surface
wv = ndi.gaussian_filter(V.astype(np.float32), 2.0); Q = np.stack([ndi.gaussian_filter(np.where(V, Pf[c], 0), 2.0) / np.maximum(wv, 1e-6) for c in range(3)])
dy = np.stack([np.gradient(Q[c], axis=0) for c in range(3)]); dx = np.stack([np.gradient(Q[c], axis=1) for c in range(3)])
n = np.cross(dy, dx, axis=0); n /= np.linalg.norm(n, axis=0, keepdims=True) + 1e-9; n *= sgn
bad = ~ndi.binary_erosion(V, iterations=3) & V
if bad.any():
    idx = ndi.distance_transform_edt(bad | ~V, return_distances=False, return_indices=True); n[:, bad] = n[:, idx[0][bad], idx[1][bad]]
n[:, ~V] = 0; Pf[:, ~V] = 0
np.savez_compressed(a.out, P=Pf, N=n.astype(np.float32), valid=V, filled=ok, cls=s['cls'], it=s['it'], win=s['win'])
print('chart', V.shape, 'valid mm2 %.1f' % (V.sum() * MM2), 'filled holes mm2 %.2f' % (ok.sum() * MM2))
