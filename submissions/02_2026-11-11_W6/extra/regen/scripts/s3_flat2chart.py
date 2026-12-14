"""s3_flat2chart.py FLAT.tifxyz OUT_chart.npz [--extra DEG] : 1 px/voxel chart (P, N, valid) from the SLIM-flattened mesh, placed by a
RIGID 2D motion (rotation + translation, no scale, no shear) in the frame of the earlier chart W5/W2 (rows horizontal), so that
coordinates of earlier studies stay comparable. The rigid motion is fitted on 3D correspondences (same 3D point in both charts)
restricted to the W2 domain; it uses no ink information. --extra adds a rotation about the centre (not used: 0)."""
import sys, os, json, argparse, numpy as np, tifffile
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument('mesh'); ap.add_argument('out'); ap.add_argument('--extra', type=float, default=0.0); a = ap.parse_args()
meta = json.load(open(os.path.join(a.mesh, 'meta.json'))); pm = np.stack([tifffile.imread(os.path.join(a.mesh, n + '.tif')) for n in 'zyx']).astype(np.float32)
vm = np.all(pm > 0, axis=0); step = 1 / float(meta['scale'][0]); h, w = vm.shape; print('flat mesh', pm.shape, 'valid nodes', int(vm.sum()), 'step', step)
r = np.load('/workdir/pommeret/ink0306/prix_out/fable0358_contact/keep/W5_geom.npz'); Q5 = r['Q'].astype(np.float32); N5 = r['N'].astype(np.float32); v5 = r['valid']
v2 = np.load('/workdir/pommeret/ink0306/prix_out/fable0358_gauche/keep/Wv2_geom.npz')['valid']
H5, W5 = v5.shape
sub = (slice(None, None, 4), slice(None, None, 4)); m = (v5 & v2)[sub]; yy, xx = np.nonzero(m); tree = cKDTree(Q5[(slice(None),) + sub][:, yy, xx].T)
ni, nj = np.nonzero(vm); d, k = tree.query(pm[:, ni, nj].T); ok = d < 3.0
src = np.stack([nj[ok] * step, ni[ok] * step], 1).astype(np.float64)          # (u, v) = (x, y) in flat px
dst = np.stack([xx[k[ok]] * 4.0, yy[k[ok]] * 4.0], 1)                          # (x, y) in the W5 frame
def kabsch(s, t):
    cs, ct_ = s.mean(0), t.mean(0); Hm = (s - cs).T @ (t - ct_); U, S_, Vt = np.linalg.svd(Hm); dd = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, dd]) @ U.T; return R, ct_ - R @ cs, dd
R, t, dd = kabsch(src, dst)
# mirrored flattening? compare with the reflected fit
srcm = src * np.array([-1, 1]); Rm, tm, _ = kabsch(srcm, dst); e = np.linalg.norm(src @ R.T + t - dst, axis=1); em = np.linalg.norm(srcm @ Rm.T + tm - dst, axis=1)
print('pairs', int(ok.sum()), 'rigid residual px median/90/99 %.2f %.2f %.2f' % tuple(np.percentile(e, [50, 90, 99])), '| mirrored fit median %.2f' % np.median(em))
mirror = np.median(em) < np.median(e)
if mirror: R, t, src, e = Rm, tm, srcm, em
ang = np.degrees(np.arctan2(R[1, 0], R[0, 0])); print('mirror', bool(mirror), 'rotation deg %.3f' % ang, 'translation', t.round(2))
if a.extra:
    c = np.array([W5 / 2, H5 / 2]); te = np.radians(a.extra); Re = np.array([[np.cos(te), -np.sin(te)], [np.sin(te), np.cos(te)]]); R = Re @ R; t = Re @ (t - c) + c
# canvas = W5 canvas; output pixel (x, y) -> flat (u, v) = R^T ((x, y) - t)
Y, X = np.meshgrid(np.arange(H5, dtype=np.float32), np.arange(W5, dtype=np.float32), indexing='ij')
u = R[0, 0] * (X - t[0]) + R[1, 0] * (Y - t[1]); v = R[0, 1] * (X - t[0]) + R[1, 1] * (Y - t[1])
if mirror: u = -u
sx = (u / step).astype(np.float32); sy = (v / step).astype(np.float32); del u, v, X, Y
idx = ndi.distance_transform_edt(~vm, return_distances=False, return_indices=True); pf = pm[:, idx[0], idx[1]]
P = np.stack([ndi.map_coordinates(pf[i], [sy, sx], order=3, mode='nearest') for i in range(3)])
V = (ndi.map_coordinates(vm.astype(np.float32), [sy, sx], order=1, mode='constant', cval=0) > 0.999) & (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
lab, n = ndi.label(V); V = lab == (1 + int(np.argmax(ndi.sum(V, lab, range(1, n + 1)))))
pr = np.stack([ndi.gaussian_filter(ndi.sobel(x_, axis=0) / 8, 2.0) for x_ in P]); pc = np.stack([ndi.gaussian_filter(ndi.sobel(x_, axis=1) / 8, 2.0) for x_ in P])
N = np.cross(pr[::-1], pc[::-1], axisa=0, axisb=0, axisc=0)[::-1]; N /= np.maximum(np.linalg.norm(N, axis=0), 1e-8)
# orientation of the normals (+N = air side) taken from W5 at the same 3D points
tree2 = cKDTree(Q5[:, ::16, ::16][:, v5[::16, ::16]].T); rn = N5[:, ::16, ::16][:, v5[::16, ::16]].T
ys, xs = np.nonzero(V[::40, ::40]); d2, j = tree2.query(P[:, ::40, ::40][:, ys, xs].T); near = d2 < 15; dots = (N[:, ::40, ::40][:, ys, xs].T[near] * rn[j[near]]).sum(1)
print('normals vs W5: n', int(near.sum()), 'median dot %.4f' % np.median(dots), 'frac same side %.4f' % (dots > 0).mean())
if np.median(dots) < 0: N = -N
N[:, ~V] = 0
cr = np.cross(pc[::-1], pr[::-1], axisa=0, axisb=0, axisc=0)[::-1]; hand = (cr * N).sum(0)[V]; print('view not mirrored (observer on the air side): frac %.5f' % (hand < 0).mean())
lr = np.linalg.norm(pr, axis=0)[V]; lc = np.linalg.norm(pc, axis=0)[V]; print('stretch d/dy pct', np.percentile(lr, [1, 5, 50, 95, 99]).round(3), 'd/dx', np.percentile(lc, [1, 5, 50, 95, 99]).round(3))
# displacement of the same 3D points between the W5 frame and the new frame (W2 domain)
print('displacement vs W5 frame on the W2 domain, px: median %.2f p90 %.2f p99 %.2f max %.2f' % tuple(np.percentile(e, [50, 90, 99, 100])))
np.savez_compressed(a.out, P=P.astype(np.float32), N=N.astype(np.float16), valid=V, R=R, t=t, mirror=mirror, extra=a.extra)
print('chart', P.shape, 'valid px', int(V.sum()), 'mm2 %.2f' % (V.sum() * 9.362e-3 ** 2))
