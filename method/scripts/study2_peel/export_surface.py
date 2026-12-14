"""export_surface.py THICK_geom.npz S_geom.npz OUT.tifxyz [--step 8] [--half 48] : 3D positions of a peeled surface in its chart
(P' = P - (h - half) * N), tifxyz export (XYZ native voxels) and metric audit (stretch along rows/cols, handedness, area)."""
import sys, os, json, argparse, numpy as np, tifffile
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
ap = argparse.ArgumentParser(); ap.add_argument('tgeom'); ap.add_argument('sgeom'); ap.add_argument('out'); ap.add_argument('--step', type=int, default=8); ap.add_argument('--half', type=int, default=48)
ap.add_argument('--name', default='surface'); ap.add_argument('--crop', default='')
a = ap.parse_args()
g = np.load(a.tgeom); P = g['P'].astype(np.float32); N = g['N'].astype(np.float32); s = np.load(a.sgeom); hs = s['hs']; valid = s['valid']; support = s['support']
Q = P - (hs - a.half)[None] * N                      # zyx
Qs = np.stack([ndi.gaussian_filter(Q[i], 2.0) for i in range(3)])     # light smoothing for metric/normal estimates
if a.crop:
    y0, y1, x0, x1 = map(int, a.crop.split(',')); Q = Q[:, y0:y1, x0:x1]; Qs = Qs[:, y0:y1, x0:x1]; valid = valid[y0:y1, x0:x1]; support = support[y0:y1, x0:x1]; N = N[:, y0:y1, x0:x1]
st = a.step
dr = (Qs[:, st:, :] - Qs[:, :-st, :])[:, ::st, ::st] ; dc = (Qs[:, :, st:] - Qs[:, :, :-st])[:, ::st, ::st]
vr = (valid[st:, :] & valid[:-st, :])[::st, ::st]; vc = (valid[:, st:] & valid[:, :-st])[::st, ::st]
lr = np.linalg.norm(dr, axis=0) / st; lc = np.linalg.norm(dc, axis=0) / st
hh = min(dr.shape[1], dc.shape[1]); ww = min(dr.shape[2], dc.shape[2]); dr = dr[:, :hh, :ww]; dc = dc[:, :hh, :ww]; vq = vr[:hh, :ww] & vc[:hh, :ww]
cr = np.cross(dc.transpose(1, 2, 0)[..., ::-1], dr.transpose(1, 2, 0)[..., ::-1])       # xyz: col x row
area = np.linalg.norm(cr, axis=-1)[vq].sum() * 9.362e-3 ** 2
nn = N[:, ::st, ::st][:, :hh, :ww].transpose(1, 2, 0)[..., ::-1]
hand = (cr * nn).sum(-1)[vq]
cosang = (dr * dc).sum(0) / np.maximum(np.linalg.norm(dr, axis=0) * np.linalg.norm(dc, axis=0), 1e-6)
rep = dict(name=a.name, chart_shape=list(valid.shape), step=st, valid_px=int(valid.sum()), support_px=int(support.sum()),
           nominal_valid_mm2=float(valid.sum() * 9.362e-3 ** 2), nominal_support_mm2=float(support.sum() * 9.362e-3 ** 2), area3d_valid_mm2=float(area),
           stretch_rows_q=[float(v) for v in np.percentile(lr[vr], [1, 5, 25, 50, 75, 95, 99])], stretch_cols_q=[float(v) for v in np.percentile(lc[vc], [1, 5, 25, 50, 75, 95, 99])],
           frac_outside_20pct=float(((np.abs(lr[:hh, :ww] - 1) > .2) | (np.abs(lc[:hh, :ww] - 1) > .2))[vq].mean()), shear_deg_q=[float(v) for v in np.degrees(np.arcsin(np.percentile(np.abs(cosang[vq]), [50, 90, 99])))],
           view_not_mirrored_fraction=float((hand < 0).mean()), convention='image = viewer in the air gap looking at the written face iff (dP/dcol x dP/drow).N_air < 0')
os.makedirs(a.out, exist_ok=True)
G = Q[:, ::st, ::st]; V = valid[::st, ::st]
for i, c in enumerate('zyx'):
    t = G[i].copy(); t[~V] = -1; tifffile.imwrite(os.path.join(a.out, c + '.tif'), t.astype(np.float32), compression='deflate')
meta = dict(format='tifxyz', type='seg', uuid=a.name, name=a.name, scale=[1 / st, 1 / st], voxelsize=9.362, scroll_source='PHerc0358',
            target_volume='20250821151737-9.362um-1.2m-113keV-masked.zarr', coordinate_system='native XYZ level 0', anatomy_certified=False,
            note='height-continuous air->papyrus top face grown from one seed inside a normal slab of the parent chart; CT only, no ink input', audit=rep)
json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
print(json.dumps(rep, indent=1))
