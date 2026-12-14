"""tifxyz2chart.py MESH.tifxyz OUT_chart.npz [--rot DEG] [--ref REF_geom.npz] : 1 voxel/px chart (P, N, valid) from a (flattened) tifxyz,
optionally rotated in its plane by DEG (counter-clockwise rotation of the content), normals oriented like the reference surface normals
(reference: any geom with Q and N; +N = air side)."""
import sys, os, json, argparse, numpy as np, tifffile, cv2
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument('mesh'); ap.add_argument('out'); ap.add_argument('--rot', type=float, default=0.0); ap.add_argument('--ref', default='/workdir/pommeret/ink0306/prix_out/fable0358_2/keep/F1_geom.npz')
ap.add_argument('--flipx', action='store_true'); a = ap.parse_args()
meta = json.load(open(os.path.join(a.mesh, 'meta.json'))); pm = np.stack([tifffile.imread(os.path.join(a.mesh, n + '.tif')) for n in 'zyx']).astype(np.float32)
vm = np.all(pm > 0, axis=0); step = 1 / float(meta['scale'][0]); h, w = vm.shape; H = int(round((h - 1) * step)) + 1; W = int(round((w - 1) * step)) + 1
# affine: output pixel -> mesh grid coordinates (with rotation about the centre)
c = ((W - 1) / 2, (H - 1) / 2); M = cv2.getRotationMatrix2D(c, a.rot, 1.0); cos, sin = abs(M[0, 0]), abs(M[0, 1]); W2 = int(H * sin + W * cos) + 2; H2 = int(H * cos + W * sin) + 2
M[0, 2] += W2 / 2 - c[0]; M[1, 2] += H2 / 2 - c[1]; Mi = cv2.invertAffineTransform(M)
yy, xx = np.meshgrid(np.arange(H2, dtype=np.float32), np.arange(W2, dtype=np.float32), indexing='ij')
if a.flipx: xx = (W2 - 1) - xx
sx = (Mi[0, 0] * xx + Mi[0, 1] * yy + Mi[0, 2]) / step; sy = (Mi[1, 0] * xx + Mi[1, 1] * yy + Mi[1, 2]) / step
# fill invalid mesh nodes by nearest valid before interpolation
idx = ndi.distance_transform_edt(~vm, return_distances=False, return_indices=True); pf = pm[:, idx[0], idx[1]]
P = np.stack([ndi.map_coordinates(pf[k], [sy, sx], order=1, mode='nearest') for k in range(3)])
V = (ndi.map_coordinates(vm.astype(np.float32), [sy, sx], order=1, mode='constant', cval=0) > 0.999) & (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
ys, xs = np.nonzero(V); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; P = P[:, y0:y1, x0:x1]; V = V[y0:y1, x0:x1]
pr = np.stack([ndi.gaussian_filter(ndi.sobel(v, axis=0) / 8, 1.5) for v in P]); pc = np.stack([ndi.gaussian_filter(ndi.sobel(v, axis=1) / 8, 1.5) for v in P])
N = np.cross(pr[::-1], pc[::-1], axisa=0, axisb=0, axisc=0)[::-1]; N /= np.maximum(np.linalg.norm(N, axis=0), 1e-8)
r = np.load(a.ref); sub = (slice(None, None, 16), slice(None, None, 16)); rv = r['valid'][sub]; tree = cKDTree(r['Q'][(slice(None),) + sub][:, rv].T); rn = r['N'].astype(np.float32)[(slice(None),) + sub][:, rv].T
ys, xs = np.nonzero(V[::40, ::40]); d, j = tree.query(P[:, ::40, ::40][:, ys, xs].T); near = d < 15; dots = (N[:, ::40, ::40][:, ys, xs].T[near] * rn[j[near]]).sum(1)
print('near ref', int(near.sum()), 'median dot', float(np.median(dots)))
if np.median(dots) < 0: N = -N
N[:, ~V] = 0
# handedness: the view must not be mirrored (observer in the air gap): (dP/dx x dP/dy) . N  must be < 0 with rows down, as in F1
cr = np.cross(pc[::-1], pr[::-1], axisa=0, axisb=0, axisc=0)[::-1]; hand = (cr * N).sum(0)[V]; print('handedness: frac (dPdx x dPdy).N < 0 :', float((hand < 0).mean()))
lr = np.linalg.norm(pr, axis=0)[V]; lc = np.linalg.norm(pc, axis=0)[V]; print('stretch rows pct', np.percentile(lr, [1, 5, 50, 95, 99]).round(3), 'cols', np.percentile(lc, [1, 5, 50, 95, 99]).round(3))
np.savez_compressed(a.out, P=P.astype(np.float32), N=N.astype(np.float16), valid=V, rot=a.rot, flipx=a.flipx)
print('chart', P.shape, 'valid px', int(V.sum()), 'mm2', V.sum() * 9.362e-3 ** 2)
