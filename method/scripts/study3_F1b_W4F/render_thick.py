"""render_thick.py MESH.tifxyz OUT.npy --half 48 : 1 voxel/pixel, 2*half+1 planes along the mesh normal, plane `half` = mesh,
index increasing INTO the papyrus (same convention and same normal orientation rule as siteb0358_sol/render_surface.py)."""
import sys, os, json, argparse
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']: os.environ[k] = '4'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, tifffile
from scipy import ndimage as ndi
from pathlib import Path
from ct import load, guard
ap = argparse.ArgumentParser(); ap.add_argument('mesh'); ap.add_argument('out'); ap.add_argument('--half', type=int, default=48)
ap.add_argument('--seed', default='10323,3362,2722'); ap.add_argument('--crop', default=''); ap.add_argument('--flipcheck', default='y')
a = ap.parse_args()
d = Path(a.mesh); meta = json.load(open(d / 'meta.json')); pm = np.stack([tifffile.imread(d / (n + '.tif')) for n in 'zyx']).astype('float32')
vm = np.all(pm >= 0, axis=0); step = 1 / float(meta['scale'][0]); H = round((pm.shape[1] - 1) * step) + 1; W = round((pm.shape[2] - 1) * step) + 1
print('MESH', d, pm.shape, 'step', step, 'render', H, W, flush=True)
rc = np.meshgrid(np.arange(H, dtype='float32') / step, np.arange(W, dtype='float32') / step, indexing='ij')
P = np.stack([ndi.map_coordinates(v, rc, order=1, mode='nearest') for v in pm]); valid = ndi.map_coordinates(vm.astype('float32'), rc, order=1, mode='nearest') > .999
if not valid.all():
    ids = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    for k in range(3): P[k, ~valid] = P[k][tuple(ids[:, ~valid])]
pr = np.stack([ndi.gaussian_filter(ndi.sobel(v, axis=0) / 8, 1.5) for v in P]); pc = np.stack([ndi.gaussian_filter(ndi.sobel(v, axis=1) / 8, 1.5) for v in P])
N = np.cross(pr[::-1], pc[::-1], axisa=0, axisb=0, axisc=0)[::-1]; nl = np.linalg.norm(N, axis=0); N /= np.maximum(nl, 1e-8)
seed = np.array(list(map(float, a.seed.split(','))))
dist = np.sum((P - seed[:, None, None]) ** 2, axis=0); dist[~valid] = 1e30; ij = np.unravel_index(np.argmin(dist), dist.shape)
if N[1][ij] < 0: N = -N
N[:, ~valid] = 0
print('seed pixel', ij, 'dist', float(np.sqrt(dist[ij])), 'normal', N[:, ij[0], ij[1]], flush=True)
if a.crop:
    y0, y1, x0, x1 = map(int, a.crop.split(','))
else: y0, y1, x0, x1 = 0, H, 0, W
C = a.half; nplane = 2 * C + 1
out = np.lib.format.open_memmap(a.out, mode='w+', dtype='u1', shape=(nplane, y1 - y0, x1 - x0))
B = 256
for r0 in range(y0, y1, B):
    for c0 in range(x0, x1, B):
        sl = (slice(r0, min(y1, r0 + B)), slice(c0, min(x1, c0 + B))); v = valid[sl]
        if not v.any(): continue
        pb = P[(slice(None),) + sl]; nn = N[(slice(None),) + sl]
        corners = np.stack([pb - C * nn, pb + C * nn]); coords = corners.transpose(1, 0, 2, 3)[:, np.broadcast_to(v, (2,) + v.shape)]
        lo = np.floor(coords.min(1) - 3).astype(int); hi = np.ceil(coords.max(1) + 4).astype(int)
        blk = load(lo, hi, quiet=True)
        for i in range(nplane):
            pts = pb - (i - C) * nn - lo[:, None, None]
            vals = ndi.map_coordinates(blk, pts, order=1, mode='constant', cval=0, prefilter=False); vals[~v] = 0
            out[i, sl[0].start - y0:sl[0].stop - y0, sl[1].start - x0:sl[1].stop - x0] = np.clip(vals + .5, 0, 255).astype('u1')
    print('ROW_DONE', r0, '/', y1, flush=True); guard()
out.flush()
np.savez_compressed(a.out.replace('.npy', '_geom.npz'), P=P[:, y0:y1, x0:x1].astype(np.float32), N=N[:, y0:y1, x0:x1].astype(np.float16), valid=valid[y0:y1, x0:x1], crop=np.array([y0, y1, x0, x1]), seed_pixel=np.array(ij))
from ct import STATS; print('RENDER_DONE', a.out, STATS, flush=True)
