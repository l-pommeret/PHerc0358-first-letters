"""s6_export_mesh.py SNAP_geom.npz OUT.tifxyz NAME [step=4] [--repair] : final tifxyz mesh (native XYZ, level 0) of the flattened, interface-snapped surface.
Node (i, j) of the mesh is chart pixel (y, x) = (step*i, step*j); one chart pixel = one voxel (9.362 um) on the surface, so the mesh grid itself
is the 2D parametrisation.  Positions are low-pass filtered (sigma 1.5 px, normalised inside the valid domain) before decimation.
--repair : cleaning of the places where the surface cannot be flattened (8-px cells stretched or compressed by more than 10 %, plus a 16-px collar).
Sizeable patches (>= 0.22 mm2) lying next to the border of the mesh (seams where the lamella-following extension reached a crumpled, compact part of the
sheet) are REMOVED from the mesh, with the rim behind them and whatever they disconnect.  Patches inside the mesh (local relief of the measured interface)
are left as measured.  The criterion is purely metric: no ink information is used.
Writes x.tif, y.tif, z.tif (float32, -1 = no surface), meta.json with a metric audit measured on the mesh quads themselves."""
import sys, os, json, numpy as np, tifffile
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from metriclib import smooth_q, cells, UM
repair = '--repair' in sys.argv; args = [a for a in sys.argv[1:] if not a.startswith('--')]
g = np.load(args[0]); out = args[1]; name = args[2]; st = int(args[3]) if len(args) > 3 else 4
Q = g['Q'].astype(np.float32); valid0 = g['valid']
valid = ndi.binary_erosion(valid0, iterations=2)                   # drop the 2-px rim where the snapping has no neighbours
Qs = smooth_q(Q, valid0, 1.5)
G = Qs[:, ::st, ::st].copy(); V = valid[::st, ::st].copy()
lab, n = ndi.label(V); V = lab == (1 + int(np.argmax(ndi.sum(V, lab, range(1, n + 1)))))
rep = np.zeros(V.shape, bool); trimmed = np.zeros(V.shape, bool)
if repair:
    c = cells(Q, valid0, 8, 2.0)                                    # same cells as the audit (positions smoothed at sigma 2 px)
    bad = ((np.abs(c['lx'] - 1) > .10) | (np.abs(c['ly'] - 1) > .10)) & c['valid']
    k = 8 // st; badn = np.zeros(V.shape, bool); b2 = np.repeat(np.repeat(bad, k, axis=0), k, axis=1); badn[:b2.shape[0], :b2.shape[1]] = b2[:V.shape[0], :V.shape[1]]
    V0 = V.copy(); rim = V0 & ~ndi.binary_erosion(V0, iterations=24 // st)               # 24-px rim: the metric of the outermost cells is not reliable, they never start a patch
    core = badn & V0 & ~rim
    patch = ndi.binary_dilation(core, iterations=16 // st) & V0
    lab, n = ndi.label(patch); ncore = ndi.sum(core, lab, range(1, n + 1)); kept_interior = 0
    for i, sl in enumerate(ndi.find_objects(lab)):
        m = 12; y0, y1, x0, x1 = max(0, sl[0].start - m), min(V.shape[0], sl[0].stop + m), max(0, sl[1].start - m), min(V.shape[1], sl[1].stop + m)
        sel = lab[y0:y1, x0:x1] == i + 1; reach = ndi.binary_dilation(sel, iterations=32 // st)
        if ncore[i] >= 40 * k * k and (reach & ~V0[y0:y1, x0:x1]).any():                 # sizeable seam (>= 40 cells = 0.22 mm2) next to the border of the mesh -> removed with the rim behind it
            trimmed[y0:y1, x0:x1] |= sel | (reach & rim[y0:y1, x0:x1])
        else: kept_interior += int(ncore[i])
    V = V0 & ~trimmed
    V = ndi.binary_opening(V, iterations=16 // st)                                       # spurs thinner than 32 px left by the trimming
    lab, n = ndi.label(V); V = lab == (1 + int(np.argmax(ndi.sum(V, lab, range(1, n + 1)))))
    print('bad 8-px cells', int(bad.sum()), '| nodes removed (border seams, their rim, what they disconnect)', int((V0 & ~V).sum()), 'mm2 %.2f' % ((V0 & ~V).sum() * (st * UM / 1000) ** 2),
          '| interior bad nodes left as measured', kept_interior, flush=True)
    np.save(os.path.join(os.path.dirname(out), '..', 'keep', name + '_removed.npy'), V0 & ~V)
# quads: metric measured on the mesh itself
ey = np.linalg.norm(G[:, 1:, :] - G[:, :-1, :], axis=0) / st; vy = V[1:, :] & V[:-1, :]
ex = np.linalg.norm(G[:, :, 1:] - G[:, :, :-1], axis=0) / st; vx = V[:, 1:] & V[:, :-1]
vq = V[1:, 1:] & V[:-1, 1:] & V[1:, :-1] & V[:-1, :-1]
a1 = np.linalg.norm(np.cross((G[:, :-1, 1:] - G[:, :-1, :-1]).transpose(1, 2, 0), (G[:, 1:, :-1] - G[:, :-1, :-1]).transpose(1, 2, 0)), axis=-1)
a2 = np.linalg.norm(np.cross((G[:, 1:, :-1] - G[:, 1:, 1:]).transpose(1, 2, 0), (G[:, :-1, 1:] - G[:, 1:, 1:]).transpose(1, 2, 0)), axis=-1)
area = float(((a1 + a2) / 2)[vq].sum() * (UM / 1000) ** 2)
q = lambda a_, m: [round(float(x), 4) for x in np.percentile(a_[m], [1, 5, 25, 50, 75, 95, 99])]
audit = dict(mesh_nodes=list(V.shape), step_voxels=st, valid_nodes=int(V.sum()), quads=int(vq.sum()), nominal_mm2=round(float(vq.sum() * (st * UM / 1000) ** 2), 3), area3d_mm2=round(area, 3),
             edge_stretch_along_rows_q1_5_25_50_75_95_99=q(ex, vx), edge_stretch_along_columns_q1_5_25_50_75_95_99=q(ey, vy),
             frac_edges_outside_20pct=round(float(np.concatenate([np.abs(ex[vx] - 1) > .2, np.abs(ey[vy] - 1) > .2]).mean()), 6),
             frac_edges_outside_10pct=round(float(np.concatenate([np.abs(ex[vx] - 1) > .1, np.abs(ey[vy] - 1) > .1]).mean()), 6),
             frac_edges_outside_5pct=round(float(np.concatenate([np.abs(ex[vx] - 1) > .05, np.abs(ey[vy] - 1) > .05]).mean()), 6),
             nodes_removed_as_not_flattenable_border_seams=int(trimmed.sum()))
os.makedirs(out, exist_ok=True)
for i, c in enumerate('zyx'):
    t = G[i].copy(); t[~V] = -1; tifffile.imwrite(os.path.join(out, c + '.tif'), t.astype(np.float32), compression='deflate')
pts = G[:, V]; bbox = [[float(pts[2].min()), float(pts[1].min()), float(pts[0].min())], [float(pts[2].max()), float(pts[1].max()), float(pts[0].max())]]
meta = dict(format='tifxyz', type='seg', uuid=name, name=name, scale=[1 / st, 1 / st], voxelsize=UM, bbox=bbox, scroll_source='PHerc0358', volume='20250821151737',
            target_volume='20250821151737-9.362um-1.2m-113keV-masked.zarr', coordinate_system='native XYZ voxels, level 0', area_cm2=round(area / 100, 4), anatomy_certified=False,
            note=('written face of one lamella at site B (crumpled core): air->papyrus interface followed in the CT only (no ink input), fold on the left unrolled, '
                  'holes and margins filled by following the same lamella, flattened as one piece with flatboi/SLIM (symmetric Dirichlet), placed by a rigid motion so that '
                  'the rows of writing are horizontal, then snapped on the measured interface; border seams that cannot be flattened removed. '
                  'Mesh node (i, j) = image pixel (4 i, 4 j); 1 image pixel = 1 voxel = 9.362 um.'),
            audit=audit)
json.dump(meta, open(os.path.join(out, 'meta.json'), 'w'), indent=1); print(json.dumps(audit, indent=1))
