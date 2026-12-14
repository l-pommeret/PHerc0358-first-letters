"""make_source_mesh.py R_geom.npz OUT.tifxyz y0,y1,x0,x1 [step] : tifxyz (XYZ native) of the peeled surface over a window of its chart."""
import sys, os, json, numpy as np, tifffile
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
g = np.load(sys.argv[1]); out = sys.argv[2]; y0, y1, x0, x1 = map(int, sys.argv[3].split(',')); step = int(sys.argv[4]) if len(sys.argv) > 4 else 12
Q = g['Q'][:, y0:y1, x0:x1]; v = g['valid'][y0:y1, x0:x1]
# light smoothing of positions before decimation (normalized inside valid)
w = ndi.gaussian_filter(v.astype(np.float32), 3.0)
Qs = np.stack([ndi.gaussian_filter(np.where(v, Q[i], 0), 3.0) / np.maximum(w, 1e-4) for i in range(3)])
G = Qs[:, ::step, ::step]; V = ndi.binary_erosion(v, iterations=4)[::step, ::step]
os.makedirs(out, exist_ok=True)
for i, c in enumerate('zyx'):
    t = G[i].copy(); t[~V] = -1; tifffile.imwrite(os.path.join(out, c + '.tif'), t.astype(np.float32), compression='deflate')
json.dump(dict(format='tifxyz', type='seg', uuid=os.path.basename(out).replace('.tifxyz', ''), name=os.path.basename(out).replace('.tifxyz', ''), scale=[1 / step, 1 / step], voxelsize=9.362,
               scroll_source='PHerc0358', target_volume='20250821151737-9.362um-1.2m-113keV-masked.zarr', anatomy_certified=False, source_window=[y0, y1, x0, x1],
               note='peeled air->papyrus top face (seed = site B), CT only'), open(os.path.join(out, 'meta.json'), 'w'), indent=1)
print('nodes', G.shape, 'valid', int(V.sum()), 'area mm2 approx', V.sum() * (step * 9.362e-3) ** 2)
