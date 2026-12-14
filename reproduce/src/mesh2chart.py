"""mesh2chart.py MESH.tifxyz OUT_chart.npz : rendering chart (P, N, valid at 1 px/voxel) computed from the tifxyz mesh ALONE.
P: cubic interpolation of the node positions; valid: pixels whose four surrounding nodes exist; N: unit normal on the air side,
N = -(dP/dx x dP/dy)/|.| in XYZ (the mesh is stored so that the written face is seen from the air side, not mirrored).
(Same computation as method/scripts/final_X5/s7_mesh2chart.py.)"""
import sys, os, json, numpy as np, tifffile
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
mesh, out = sys.argv[1], sys.argv[2]
meta = json.load(open(os.path.join(mesh, 'meta.json'))); st = int(round(1 / float(meta['scale'][0])))
pm = np.stack([tifffile.imread(os.path.join(mesh, n + '.tif')) for n in 'zyx']).astype(np.float32); vm = np.all(pm > 0, axis=0); h, w = vm.shape
H, W = (h - 1) * st + 1, (w - 1) * st + 1
idx = ndi.distance_transform_edt(~vm, return_distances=False, return_indices=True); pf = pm[:, idx[0], idx[1]]
yy, xx = np.meshgrid(np.arange(H, dtype=np.float32) / st, np.arange(W, dtype=np.float32) / st, indexing='ij')
P = np.stack([ndi.map_coordinates(pf[i], [yy, xx], order=3, mode='nearest') for i in range(3)])
V = ndi.map_coordinates(vm.astype(np.float32), [yy, xx], order=1, mode='constant', cval=0) > 0.999
del yy, xx
pr = np.stack([ndi.gaussian_filter(ndi.sobel(x_, axis=0) / 8, 2.0) for x_ in P]); pc = np.stack([ndi.gaussian_filter(ndi.sobel(x_, axis=1) / 8, 2.0) for x_ in P])
# zyx storage: cross product computed in xyz, returned in zyx
N = -np.cross(pc[::-1], pr[::-1], axisa=0, axisb=0, axisc=0)[::-1]; N /= np.maximum(np.linalg.norm(N, axis=0), 1e-8); N[:, ~V] = 0
np.savez_compressed(out, P=P.astype(np.float32), N=N.astype(np.float16), valid=V)
print('chart from mesh', P.shape, 'valid px', int(V.sum()), 'mm2 %.2f' % (V.sum() * 9.362e-3 ** 2))
