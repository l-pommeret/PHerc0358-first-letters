"""p15_export.py MAIN VARIANT : light deliverables: maps (npz, key 'array', float16), masks, and the snapped surface of MAIN as a tifxyz (one node every 4 voxels)."""
import sys, os, json, shutil, numpy as np, tifffile
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
T, T2 = sys.argv[1], sys.argv[2]; D = '/dev/shm/pommeret_fable0358_plaque/'; F = D + 'final/'; UM = 9.362
for d in ('maps', 'surfaces', 'private'): os.makedirs(F + d, exist_ok=True)
for tag, lst in [(T, ['cons_rv3tta', 'cons_rv3tta_FORWARD', 'rv3_o+00_reverse', 'rv3_o+00_reverse_shuffle', 'min5_rv3', 'tube_o+00_reverse', 'u3d_o+00_reverse', 'trace_o+00_reverse', 'geo4', 'tube_o+00_forward', 'u3d_o+00_forward', 'trace_o+00_forward']), (T2, ['cons_rv3tta', 'cons_rv3tta_FORWARD', 'rv3_o+00_reverse_shuffle', 'u3d_o+00_reverse', 'u3d_o+00_forward'])]:
    for t in lst: shutil.copyfile(D + 'maps/%s_%s.npz' % (tag, t), F + 'maps/%s_%s.npz' % (tag, t))
    g = np.load(D + '%s_geom.npz' % tag); a = np.load(D + '%s_aux.npz' % tag); c = np.load(D + 'keep/%s_chart.npz' % tag)
    np.savez_compressed(F + 'maps/%s_masks.npz' % tag, valid=g['valid'], support=g['support'], air_gap_voxels=np.nan_to_num(a['gap'], nan=255).astype(np.uint8), former_hole_of_X3=np.load(D + '%s_holemask.npy' % tag), source_label=c['lab'], fold_c=np.round(c['cc']).astype(np.int16), fold_s=np.round(c['ss']).astype(np.int16), x3_chart_y=np.nan_to_num(a['x3y'], nan=-1).astype(np.int16), x3_chart_x=np.nan_to_num(a['x3x'], nan=-1).astype(np.int16))
    shutil.copyfile(D + 'maps/derived/%s_CT_under_surface.npz' % tag, F + 'maps/%s_CT_under_surface.npz' % tag); shutil.copyfile(D + '%s_marks.json' % tag, F + 'private/%s_marks.json' % tag)
shutil.copyfile(D + '%s_windows.json' % T, F + 'private/%s_windows.json' % T)
TS = sys.argv[3] if len(sys.argv) > 3 else T; g = np.load(D + '%s_geom.npz' % TS); Q = g['Q'].astype(np.float64); val = g['valid']; sup = g['support']; st = 4
w = ndi.gaussian_filter(val.astype(np.float64), 1.5); Qs = np.stack([ndi.gaussian_filter(np.where(val, Q[i], 0), 1.5) / np.maximum(w, 1e-6) for i in range(3)]); G = Qs[:, ::st, ::st]; V = ndi.binary_erosion(val, iterations=2)[::st, ::st]
name = 'PHerc0358_siteB_plaque_%s' % TS; out = F + 'surfaces/%s.tifxyz' % name; os.makedirs(out, exist_ok=True)
for comp, i in (('x', 2), ('y', 1), ('z', 0)):
    t = G[i].copy(); t[~V] = -1; tifffile.imwrite(os.path.join(out, comp + '.tif'), t.astype(np.float32), compression='deflate')
ex = np.linalg.norm(G[:, :, 1:] - G[:, :, :-1], axis=0) / st; ey = np.linalg.norm(G[:, 1:] - G[:, :-1], axis=0) / st; vx = V[:, 1:] & V[:, :-1]; vy = V[1:] & V[:-1]; e = np.concatenate([ex[vx], ey[vy]])
q = V[1:, 1:] & V[:-1, 1:] & V[1:, :-1] & V[:-1, :-1]; a1 = np.linalg.norm(np.cross(G[:, :-1, 1:] - G[:, :-1, :-1], G[:, 1:, :-1] - G[:, :-1, :-1], axis=0), axis=0); a2 = np.linalg.norm(np.cross(G[:, 1:, :-1] - G[:, 1:, 1:], G[:, :-1, 1:] - G[:, 1:, 1:], axis=0), axis=0); area = ((a1 + a2) / 2)[q].sum() * (UM / 1000) ** 2
P = np.stack([G[2][V], G[1][V], G[0][V]], 1); bbox = [P.min(0).tolist(), P.max(0).tolist()]
meta = dict(format='tifxyz', type='seg', uuid=name, name=name, scale=[1 / st, 1 / st], voxelsize=UM, bbox=bbox, scroll_source='PHerc0358', volume='20250821151737', target_volume='20250821151737-9.362um-1.2m-113keV-masked.zarr', coordinate_system='native XYZ voxels, level 0',
            area_cm2=round(area / 100, 4), anatomy_certified=False,
            note='local piece of the written face of the lamella of site B followed THROUGH the left fold at rows 2-3 (lower limb with the dotted upright of row 3, fold line, upper limb / flank with its sign of row 3), covering the patch removed from the X3 mesh. Lower limb = surface of the earlier joined chart restricted to the limb; upper limb = air-face state of the flank (study fable0358_flanc, RB2), joined at the foot of the flank section by section; flattened on its own (as-rigid-as-possible on the 3-D triangles, no fibre condition, no ink input); re-centred on the air->papyrus interface where it is measured (%.0f %% of the nodes), smooth fill elsewhere. Node (i, j) = pixel (4 i, 4 j) of the maps of this study. Small-scale metric is rougher than on X3 (see the report).' % (100 * sup[val].mean()),
            audit=dict(mesh_nodes=list(V.shape), step_voxels=st, valid_nodes=int(V.sum()), area3d_mm2=round(float(area), 2), frac_edges_outside_10pct=round(float((np.abs(e - 1) > 0.1).mean()), 5), frac_edges_outside_20pct=round(float((np.abs(e - 1) > 0.2).mean()), 5), edge_stretch_q1_5_50_95_99=[round(float(v), 4) for v in np.percentile(e, [1, 5, 50, 95, 99])]))
json.dump(meta, open(os.path.join(out, 'meta.json'), 'w'), indent=1); print(json.dumps(meta['audit'])); print('area cm2', meta['area_cm2'])
