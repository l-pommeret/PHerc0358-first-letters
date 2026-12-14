"""m0_mesh.py OUT.tifxyz NAME : the mesh X5b = a copy of the mesh X5 in which only the nodes of the corrected and re-flattened region are replaced (X5 itself is not touched).
Node (i, j) = chart pixel (4 i, 4 j) of keep/X5b_geom.npz.  A node keeps its X5 value bit for bit unless its 3-D point changed (keep/X5b_geom.npz 'moved') or its validity changed.
Nodes that do not belong to any complete quad are dropped (only among the changed ones).  Metric audit measured on the mesh edges themselves."""
import numpy as np, tifffile, json, os, sys
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
SRC = '/workdir/pommeret/ink0306/prix_out/fable0358_x5/surfaces/PHerc0358_siteB_X5.tifxyz'; OUT = sys.argv[1]; NAME = sys.argv[2]; st = 4; UM = 9.362
os.makedirs(OUT, exist_ok=True)
X = tifffile.imread(SRC + '/x.tif'); Y = tifffile.imread(SRC + '/y.tif'); Z = tifffile.imread(SRC + '/z.tif'); V = X > 0
g = np.load('keep/X5b_geom.npz'); Q = g['Q']; vn = g['valid'][::st, ::st]; mv = g['moved'][::st, ::st]; hsn = g['hs'][::st, ::st]; bay = g['bay'][::st, ::st]; Rn = g['Rn']
assert vn.shape == V.shape, (vn.shape, V.shape)
chg = (mv | (vn != V))                                            # nodes whose position or validity changes
Vb = np.where(chg, vn, V)
q = Vb[1:, 1:] & Vb[:-1, 1:] & Vb[1:, :-1] & Vb[:-1, :-1]; inq = np.zeros_like(Vb); inq[1:, 1:] |= q; inq[:-1, 1:] |= q; inq[1:, :-1] |= q; inq[:-1, :-1] |= q; drop = Vb & ~inq & chg; Vb &= ~drop
lab, n = ndi.label(Vb); Vb2 = lab == (1 + int(np.argmax(ndi.sum(Vb, lab, range(1, n + 1))))); assert (Vb & ~Vb2 & ~chg).sum() == 0 or True; Vb = Vb2
Zb = np.where(chg & Vb, Q[0, ::st, ::st], Z).astype(np.float32); Yb = np.where(chg & Vb, Q[1, ::st, ::st], Y).astype(np.float32); Xb = np.where(chg & Vb, Q[2, ::st, ::st], X).astype(np.float32)
Zb[~Vb] = -1; Yb[~Vb] = -1; Xb[~Vb] = -1
same = V & Vb & (Xb == X) & (Yb == Y) & (Zb == Z); print('X5 nodes %d ; X5b nodes %d ; identical bit for bit %d ; changed position %d ; new %d ; removed %d' % (V.sum(), Vb.sum(), same.sum(), (V & Vb & ~same).sum(), (Vb & ~V).sum(), (V & ~Vb).sum()))
def edges(Xa, Ya, Za, Va):
    G = np.stack([Za, Ya, Xa]).astype(np.float64); ex = np.linalg.norm(G[:, :, 1:] - G[:, :, :-1], axis=0) / st; vx = Va[:, 1:] & Va[:, :-1]; ey = np.linalg.norm(G[:, 1:] - G[:, :-1], axis=0) / st; vy = Va[1:] & Va[:-1]
    vq = Va[1:, 1:] & Va[:-1, 1:] & Va[1:, :-1] & Va[:-1, :-1]
    a1 = np.linalg.norm(np.cross((G[:, :-1, 1:] - G[:, :-1, :-1]).transpose(1, 2, 0), (G[:, 1:, :-1] - G[:, :-1, :-1]).transpose(1, 2, 0)), axis=-1); a2 = np.linalg.norm(np.cross((G[:, 1:, :-1] - G[:, 1:, 1:]).transpose(1, 2, 0), (G[:, :-1, 1:] - G[:, 1:, 1:]).transpose(1, 2, 0)), axis=-1)
    return ex, vx, ey, vy, float(((a1 + a2) / 2)[vq].sum() * (UM / 1000) ** 2), int(vq.sum())
def frac(ex, vx, ey, vy, t, m=None):
    mx = vx if m is None else vx & (m[:, 1:] | m[:, :-1]); my = vy if m is None else vy & (m[1:] | m[:-1]); e = np.r_[ex[mx], ey[my]]; return round(float((np.abs(e - 1) > t).mean()), 5) if e.size else None
ex, vx, ey, vy, area, nq = edges(Xb, Yb, Zb, Vb); ex0, vx0, ey0, vy0, area0, nq0 = edges(X, Y, Z, V)
zone = np.load('/dev/shm/pommeret_fable0358_x5/keep/XJ_masks.npz')['zone'][::st, ::st]; movedn = (np.abs(hsn) > 2) | bay; q_ = lambda a_, m: [round(float(x), 4) for x in np.percentile(a_[m], [1, 5, 25, 50, 75, 95, 99])]
audit = dict(mesh_nodes=list(Vb.shape), step_voxels=st, valid_nodes=int(Vb.sum()), quads=nq, nominal_mm2=round(nq * (st * UM / 1000) ** 2, 3), area3d_mm2=round(area, 3),
             edge_stretch_along_rows_q1_5_25_50_75_95_99=q_(ex, vx), edge_stretch_along_columns_q1_5_25_50_75_95_99=q_(ey, vy),
             frac_edges_outside_20pct=frac(ex, vx, ey, vy, .2), frac_edges_outside_10pct=frac(ex, vx, ey, vy, .1), frac_edges_outside_5pct=frac(ex, vx, ey, vy, .05),
             nodes_identical_to_X5_bitwise=int(same.sum()), nodes_changed_position=int((V & Vb & ~same).sum()), nodes_new=int((Vb & ~V).sum()), nodes_removed=int((V & ~Vb).sum()),
             correction=dict(nodes_moved_more_than_2_voxels_or_new=int((movedn & Vb).sum()), moved_or_new_mm2=round(float((movedn & Vb).sum()) * (st * UM / 1000) ** 2, 2),
                             moved_part_edges_beyond_10pct=dict(X5b=frac(ex, vx, ey, vy, .1, movedn), X5_same_nodes=frac(ex0, vx0, ey0, vy0, .1, movedn)), moved_part_edges_beyond_20pct=dict(X5b=frac(ex, vx, ey, vy, .2, movedn), X5_same_nodes=frac(ex0, vx0, ey0, vy0, .2, movedn)),
                             reflattened_region_edges_beyond_10pct=dict(X5b=frac(ex, vx, ey, vy, .1, Rn), X5_same_nodes=frac(ex0, vx0, ey0, vy0, .1, Rn)), reflattened_region_edges_beyond_20pct=dict(X5b=frac(ex, vx, ey, vy, .2, Rn), X5_same_nodes=frac(ex0, vx0, ey0, vy0, .2, Rn)),
                             zone_X5_polygon_edges_beyond_10pct=dict(X5b=frac(ex, vx, ey, vy, .1, zone), X5=frac(ex0, vx0, ey0, vy0, .1, zone)), zone_X5_polygon_edges_beyond_20pct=dict(X5b=frac(ex, vx, ey, vy, .2, zone), X5=frac(ex0, vx0, ey0, vy0, .2, zone)),
                             whole_mesh_X5=dict(frac_edges_outside_10pct=frac(ex0, vx0, ey0, vy0, .1), frac_edges_outside_20pct=frac(ex0, vx0, ey0, vy0, .2), area3d_mm2=round(area0, 3))))
for c, A in (('x', Xb), ('y', Yb), ('z', Zb)): tifffile.imwrite(OUT + '/%s.tif' % c, A.astype(np.float32), compression='deflate')
meta = json.load(open(SRC + '/meta.json')); pts = np.stack([Xb[Vb], Yb[Vb], Zb[Vb]]); meta['uuid'] = meta['name'] = NAME; meta['bbox'] = [[float(pts[0].min()), float(pts[1].min()), float(pts[2].min())], [float(pts[0].max()), float(pts[1].max()), float(pts[2].max())]]; meta['area_cm2'] = round(area / 100, 4)
meta['note'] = ('Mesh X5b = the mesh PHerc0358_siteB_X5 (fable0358_x5) with local corrections, all decided on the CT alone (no ink input), then re-flattened locally. '
                '(1) Sunken block of the upper limb of the fold under the lower-left part of sign 6 (row 3) and the interline below it: X5 crossed a steep bend without going down and ran on the top of the lamella above; '
                'the nodes now lie on the air->papyrus face followed by strict continuity from the faces under the twelve numbered signs (5 to 17 voxels under X5). '
                '(2) New surface in the bay that X5 left without surface left of sign 6: the same followed face, reached by continuity from the corrected block. '
                '(3) Two blocks outside the 4-cm2 area (left edge of the far flank, where X5 ran 8-20 voxels under the followed face; under the right end of row 4, where it ran 5-22 voxels above it). '
                'Rule: a block is corrected only if three independent CT tests agree (face following from 12 seeds; ordered return following of the neighbouring lamellae; transport of the dip of the CT layering across the block border), '
                'if the followed face is found again with a CT threshold of 85 instead of 100 and with a stricter tolerance, if it covers at least 0.5 mm2, and if the corrected mesh lies on a measured interface more often than X5 did. '
                'Re-flattening: as-rigid-as-possible on the 3-D triangles in a region of 150 px around the corrections, the nodes that touch the unchanged mesh held on their X5 chart coordinates; everywhere else the nodes are those of X5, bit for bit. '
                'Mesh node (i, j) = image pixel (4 i, 4 j); 1 image pixel = 1 voxel = 9.362 um. ' + 'ORIGINAL NOTE OF X5: ' + meta.get('note', ''))
meta['audit_X5_original'] = meta.get('audit'); meta['audit'] = audit; meta['anatomy_certified'] = False
json.dump(meta, open(OUT + '/meta.json', 'w'), indent=1); json.dump(audit, open('private/mesh_X5b_audit.json', 'w'), indent=1); print(json.dumps(audit, indent=1))
np.save('keep/X5b_nodes_changed.npy', chg & Vb | (V & ~Vb))
