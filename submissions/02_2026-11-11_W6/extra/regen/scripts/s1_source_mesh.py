"""s1_source_mesh.py OUT.tifxyz [step] : source mesh for the final flattening.
Input geometry: surface W5 of study fable0358_contact (3D position of every chart pixel, CT only).  Kept: the whole W2 domain
(study fable0358_gauche) and, among the pixels added by W5 (filled holes, extended margins), those inside the box of the text
region enlarged by about 1.5 mm; the far extensions into the compact mass (below row 4, left margin) are dropped.
Positions are lightly smoothed (sigma 3 px, normalised) and decimated; no ink information is read."""
import sys, os, json, numpy as np, tifffile
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
out = sys.argv[1]; step = int(sys.argv[2]) if len(sys.argv) > 2 else 8
g = np.load('/workdir/pommeret/ink0306/prix_out/fable0358_contact/keep/W5_geom.npz'); Q = g['Q'].astype(np.float32); v5 = g['valid']
v2 = np.load('/workdir/pommeret/ink0306/prix_out/fable0358_gauche/keep/Wv2_geom.npz')['valid']
BOX = [600, 3100, 450, 2850]                      # rows, cols on the W5 canvas
box = np.zeros(v5.shape, bool); box[BOX[0]:BOX[1], BOX[2]:BOX[3]] = True
keep = v5 & (v2 | box)
# drop small islands and fill pin-holes so that the mesh is one clean piece
lab, n = ndi.label(keep); sizes = ndi.sum(keep, lab, range(1, n + 1)); keep = lab == (1 + int(np.argmax(sizes)))
keep = ndi.binary_fill_holes(keep) & v5
print('W5 valid mm2 %.1f  kept mm2 %.1f  (W2 domain %.1f, added kept %.1f, added dropped %.1f)' % tuple(x.sum() * 9.362e-3 ** 2 for x in [v5, keep, keep & v2, keep & ~v2, v5 & ~keep]))
w = ndi.gaussian_filter(keep.astype(np.float32), 3.0)
Qs = np.stack([ndi.gaussian_filter(np.where(keep, Q[i], 0), 3.0) / np.maximum(w, 1e-4) for i in range(3)])
G = Qs[:, ::step, ::step]; V = ndi.binary_erosion(keep, iterations=2)[::step, ::step]
os.makedirs(out, exist_ok=True)
for i, c in enumerate('zyx'):
    t = G[i].copy(); t[~V] = -1; tifffile.imwrite(os.path.join(out, c + '.tif'), t.astype(np.float32), compression='deflate')
nm = os.path.basename(out).replace('.tifxyz', '')
json.dump(dict(format='tifxyz', type='seg', uuid=nm, name=nm, scale=[1 / step, 1 / step], voxelsize=9.362, scroll_source='PHerc0358',
               target_volume='20250821151737-9.362um-1.2m-113keV-masked.zarr', anatomy_certified=False, source_box=BOX,
               note='source mesh (not flattened) of the site-B written face: W5 positions, trimmed, CT only'), open(os.path.join(out, 'meta.json'), 'w'), indent=1)
np.savez_compressed(os.path.join(os.path.dirname(out), '..', 'keep', 'src_keep_mask.npz'), keep=keep)
print('nodes', G.shape, 'valid', int(V.sum()), 'area mm2 approx', V.sum() * (step * 9.362e-3) ** 2)
