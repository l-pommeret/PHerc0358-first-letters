"""grow2mesh.py GROW.npz BASE_geom.npz OUT.tifxyz [dec] : merge the 3D-grown exposed face (grid at `step` px of the base flat chart, padded)
with the base surface, fill small holes smoothly (contacts), write a tifxyz grid (every `dec`-th node) for re-flattening."""
import sys, os, json, numpy as np, tifffile
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
z = np.load(sys.argv[1]); b = np.load(sys.argv[2]); out = sys.argv[3]; dec = int(sys.argv[4]) if len(sys.argv) > 4 else 2
st = int(z['step']); pad = int(z['pad']); V = z['valid']; init = z['init']; Qg = z['Q'].astype(np.float32); H, W = V.shape
new = V & ~init; dens = ndi.uniform_filter(V.astype(np.float32), 5); newc = new & (dens >= 0.4)
lab, nl = ndi.label(newc | init, structure=np.ones((3, 3))); sizes = ndi.sum(np.ones_like(lab), lab, np.arange(1, nl + 1)); big = np.zeros(nl + 1, bool); big[1:] = sizes >= 200
Vc = (newc | init) & big[lab]; print('grown nodes kept', int((Vc & ~init).sum()), 'of', int(new.sum()), '; mm2', (Vc & ~init).sum() * (st * 9.362e-3) ** 2)
Qb = np.pad(b['Q'][:, ::st, ::st].astype(np.float32), ((0, 0), (pad, pad), (pad, pad))); Vb = np.pad(b['valid'][::st, ::st], pad)
Q = np.where(Vc[None], Qg, 0); known = Vc.copy()   # measured nodes only: the base margin may leave the sheet at the fold
# fill: nodes within 12 grid steps of the measured surface, by normalized convolution of the known positions
dist = ndi.distance_transform_edt(~Vc); fill = (~known) & (dist <= 12)
def nconv(sig):
    w = ndi.gaussian_filter(known.astype(np.float32), sig); return np.stack([ndi.gaussian_filter(np.where(known, Q[k], 0), sig) for k in range(3)]) / np.maximum(w, 1e-6), w
q4, w4 = nconv(3.0); q10, w10 = nconv(8.0); Qf = np.where(w4[None] > 0.15, q4, q10); ok = fill & (w10 > 0.02)
Q = np.where(ok[None], Qf, Q); valid = known | ok
# light smoothing of all positions (normalized), as for the first mesh
w = ndi.gaussian_filter(valid.astype(np.float32), 1.0); Qs = np.stack([ndi.gaussian_filter(np.where(valid, Q[k], 0), 1.0) for k in range(3)]) / np.maximum(w, 1e-6)
valid = ndi.binary_erosion(valid, iterations=1)
ys, xs = np.nonzero(valid); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
G = Qs[:, y0:y1:dec, x0:x1:dec]; Vd = valid[y0:y1:dec, x0:x1:dec]; M = Vc[y0:y1:dec, x0:x1:dec]
os.makedirs(out, exist_ok=True)
for i, c in enumerate('zyx'):
    t = G[i].copy(); t[~Vd] = -1; tifffile.imwrite(os.path.join(out, c + '.tif'), t.astype(np.float32), compression='deflate')
tifffile.imwrite(os.path.join(out, 'measured_mask.tif'), (M & Vd).astype(np.uint8) * 255, compression='deflate')
name = os.path.basename(out).replace('.tifxyz', '')
json.dump(dict(format='tifxyz', type='seg', uuid=name, name=name, scale=[1 / (st * dec), 1 / (st * dec)], voxelsize=9.362, scroll_source='PHerc0358', target_volume='20250821151737-9.362um-1.2m-113keV-masked.zarr',
               anatomy_certified=False, note='air->papyrus face followed through the fold (chart peel + 3D exposed-face growth), CT only, before re-flattening'), open(os.path.join(out, 'meta.json'), 'w'), indent=1)
print('nodes', G.shape, 'valid', int(Vd.sum()), 'measured', int((M & Vd).sum()), 'area mm2 approx', Vd.sum() * (st * dec * 9.362e-3) ** 2)
