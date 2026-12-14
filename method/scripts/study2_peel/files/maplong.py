import numpy as np, sys, json, tifffile
sys.dont_write_bytecode = True
from scipy.spatial import cKDTree
from pathlib import Path
S = Path('/workdir/pommeret/ink0306/prix_out/siteb0358_sol/surfaces')
for nm in ['B_long_flat.tifxyz', 'B_patch_flat.tifxyz', 'B_long.tifxyz', 'B_long_source.tifxyz', 'B_grow_long.tifxyz', 'B_long_QC.tifxyz']:
    d = S / nm
    if not d.exists(): print(nm, 'missing'); continue
    meta = json.load(open(d / 'meta.json')); z = tifffile.imread(d / 'z.tif'); v = z > 0
    print(nm, z.shape, 'scale', meta.get('scale'), 'valid', int(v.sum()), {k: meta[k] for k in meta if k in ('source', 'area_cm2', 'note')})
def load(nm):
    d = S / nm; meta = json.load(open(d / 'meta.json')); P = np.stack([tifffile.imread(d / (c + '.tif')) for c in 'zyx']).astype(np.float32); return P, (P > 0).all(0), 1 / float(meta['scale'][0])
PL, VL, sL = load('B_long_flat.tifxyz'); PP, VP, sP = load('B_patch_flat.tifxyz')
tree = cKDTree(PL[:, VL].T); ij = np.argwhere(VL)
pts = PP[:, VP].T; d, idx = tree.query(pts)
print('patch nodes', len(pts), 'dist to long nodes pct', np.percentile(d, [50, 90, 99, 100]))
bb = ij[idx]; print('B_long node bbox of patch: rows', bb[:, 0].min(), bb[:, 0].max(), 'cols', bb[:, 1].min(), bb[:, 1].max(), 'step', sL, 'long grid', VL.shape)
# seed and marks
for name, xyz in [('B', (2722, 3362, 10323)), ('Y', (3081, 3348, 9909)), ('N', (2558, 3741, 9264)), ('loop', (2416, 4235, 9076))]:
    q = np.array(xyz[::-1], float); dd, k = tree.query(q); print(name, 'long node', ij[k], 'px', ij[k] * sL, 'dist', dd)
    dP = np.sqrt(((PP - q[:, None, None]) ** 2).sum(0)); dP[~VP] = 1e9; k2 = np.unravel_index(dP.argmin(), dP.shape); print('   patch node', k2, 'px', np.array(k2) * sP, 'dist', dP[k2])
