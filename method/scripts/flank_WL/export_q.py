"""export_q.py GEOM.npz OUT.tifxyz NAME [step] : tifxyz export + metric audit for a surface given by its 3D position field Q (zyx)."""
import sys, os, json, numpy as np, tifffile
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
g = np.load(sys.argv[1]); out = sys.argv[2]; name = sys.argv[3]; st = int(sys.argv[4]) if len(sys.argv) > 4 else 8
Q = g['Q'].astype(np.float32); valid = g['valid']; support = g['support']; N = g['N'].astype(np.float32) if 'N' in g.files else None
Qs = np.stack([ndi.gaussian_filter(Q[i], 2.0) for i in range(3)])
dr = (Qs[:, st:, :] - Qs[:, :-st, :])[:, ::st, ::st]; dc = (Qs[:, :, st:] - Qs[:, :, :-st])[:, ::st, ::st]
vr = (valid[st:, :] & valid[:-st, :])[::st, ::st]; vc = (valid[:, st:] & valid[:, :-st])[::st, ::st]
lr = np.linalg.norm(dr, axis=0) / st; lc = np.linalg.norm(dc, axis=0) / st
hh = min(dr.shape[1], dc.shape[1]); ww = min(dr.shape[2], dc.shape[2]); dr = dr[:, :hh, :ww]; dc = dc[:, :hh, :ww]; vq = vr[:hh, :ww] & vc[:hh, :ww]
cr = np.cross(dc.transpose(1, 2, 0)[..., ::-1], dr.transpose(1, 2, 0)[..., ::-1]); area = float(np.linalg.norm(cr, axis=-1)[vq].sum() * 9.362e-3 ** 2)
cosang = (dr * dc).sum(0) / np.maximum(np.linalg.norm(dr, axis=0) * np.linalg.norm(dc, axis=0), 1e-6)
sq = ndi.binary_erosion(ndi.binary_closing(support, iterations=3), iterations=2)[::st, ::st][:hh, :ww] & vq
rep = dict(name=name, chart_shape=list(valid.shape), step=st, valid_px=int(valid.sum()), support_px=int(support.sum()), nominal_valid_mm2=float(valid.sum() * 9.362e-3 ** 2),
           nominal_support_mm2=float(support.sum() * 9.362e-3 ** 2), area3d_valid_mm2=area,
           stretch_rows_q_1_5_25_50_75_95_99=[float(v) for v in np.percentile(lr[vr], [1, 5, 25, 50, 75, 95, 99])], stretch_cols_q_1_5_25_50_75_95_99=[float(v) for v in np.percentile(lc[vc], [1, 5, 25, 50, 75, 95, 99])],
           frac_outside_20pct_valid=float(((np.abs(lr[:hh, :ww] - 1) > .2) | (np.abs(lc[:hh, :ww] - 1) > .2))[vq].mean()),
           frac_outside_20pct_on_support=float(((np.abs(lr[:hh, :ww] - 1) > .2) | (np.abs(lc[:hh, :ww] - 1) > .2))[sq].mean()),
           frac_outside_10pct_on_support=float(((np.abs(lr[:hh, :ww] - 1) > .1) | (np.abs(lc[:hh, :ww] - 1) > .1))[sq].mean()),
           shear_deg_q_50_90_99=[float(v) for v in np.degrees(np.arcsin(np.percentile(np.abs(cosang[vq]), [50, 90, 99])))])
if N is not None:
    nn = N[:, ::st, ::st][:, :hh, :ww].transpose(1, 2, 0)[..., ::-1]; hand = (cr * nn).sum(-1)[vq]; rep['view_not_mirrored_fraction'] = float((hand < 0).mean())
os.makedirs(out, exist_ok=True); G = Q[:, ::st, ::st]; V = valid[::st, ::st]
for i, c in enumerate('zyx'):
    t = G[i].copy(); t[~V] = -1; tifffile.imwrite(os.path.join(out, c + '.tif'), t.astype(np.float32), compression='deflate')
json.dump(dict(format='tifxyz', type='seg', uuid=name, name=name, scale=[1 / st, 1 / st], voxelsize=9.362, scroll_source='PHerc0358', target_volume='20250821151737-9.362um-1.2m-113keV-masked.zarr',
               coordinate_system='native XYZ level 0', anatomy_certified=False, note='air->papyrus face of the site-B sheet: surface W2 of fable0358_gauche (lower limb of the left fold, rows 1-4) joined to the upper limb of the same fold (face followed by height continuity of the exposed interface from the row-2 flank down to rows 3-4, incremental re-charting, CT only), rigid placement on common 3-D points, then ONE flatboi/SLIM flattening of the joined mesh ; the hinge strip between both limbs at rows 3-4 and the holes are interpolated ; no ink input', audit=rep),
          open(os.path.join(out, 'meta.json'), 'w'), indent=1)
print(json.dumps(rep, indent=1))
