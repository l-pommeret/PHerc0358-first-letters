"""m0_mesh_c.py OUT.tifxyz NAME NEWIDS : the mesh X5c = a copy of the mesh X5b in which only the nodes of the NEW corrected and re-flattened parts are replaced.
keep/X5b_geom.npz of the current directory comes from d0_correction.py / d1_reflat.py run with ALL the blocks (those of X5b first, then the new ones, ids NEWIDS = comma-separated
indices in private/deviation_blocks_100.json).  A connected part of the re-flattened node region Rn is NEW if it contains a node moved by one of the new blocks (keep/COR.npz : blab).
Inside the new parts a node takes the value of the new geometry if its 3-D point or its validity changed with respect to X5 ; everywhere else it keeps its X5b value bit for bit.
Check printed: in the old parts, the new run reproduces the nodes of X5b (maximum distance).  Metric audit on the mesh edges, as in m0_mesh.py.  X5 and X5b are not touched."""
import numpy as np, tifffile, json, os, sys
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
X5 = '/workdir/pommeret/ink0306/prix_out/fable0358_x5/surfaces/PHerc0358_siteB_X5.tifxyz'; X5B = '/dev/shm/pommeret_fable0358_x5b/surfaces/PHerc0358_siteB_X5b.tifxyz'
OUT = sys.argv[1]; NAME = sys.argv[2]; NEW = [int(a) for a in sys.argv[3].split(',')]; st = 4; UM = 9.362; os.makedirs(OUT, exist_ok=True)
R = lambda d, c: tifffile.imread(d + '/%s.tif' % c)
X0, Y0, Z0 = R(X5, 'x'), R(X5, 'y'), R(X5, 'z'); V0 = X0 > 0; Xb, Yb, Zb = R(X5B, 'x'), R(X5B, 'y'), R(X5B, 'z'); Vb = Xb > 0
g = np.load('keep/X5b_geom.npz'); Q = g['Q']; vn = g['valid'][::st, ::st]; mv = g['moved'][::st, ::st]; hsn = g['hs'][::st, ::st]; bay = g['bay'][::st, ::st]; Rn = g['Rn']
C = np.load('keep/COR.npz'); blab = C['blab']; cb = json.load(open('private/correction_blocks.json')); newlab = [i + 1 for i, c in enumerate(cb) if c['block'] in NEW]; assert len(newlab) == len(NEW), (newlab, NEW)
seedn = np.zeros(V0.shape, bool); ys, xs = np.nonzero(np.isin(blab, newlab)); seedn[np.clip(np.round(ys / st).astype(int), 0, V0.shape[0] - 1), np.clip(np.round(xs / st).astype(int), 0, V0.shape[1] - 1)] = True
lab, n = ndi.label(ndi.binary_dilation(Rn, iterations=3)); ids = np.unique(lab[seedn & (lab > 0)]); newpart = np.isin(lab, ids) & (lab > 0); oldpart = (lab > 0) & ~newpart
assert not (newpart & (Xb != X0) & V0 & Vb).any(), 'a new part overlaps nodes that X5b already moved'
chg = (mv | (vn != V0)) & newpart                                   # nodes of the new parts whose position or validity changes with respect to X5 (= X5b there)
Vc = np.where(chg, vn, Vb)
q = Vc[1:, 1:] & Vc[:-1, 1:] & Vc[1:, :-1] & Vc[:-1, :-1]; inq = np.zeros_like(Vc); inq[1:, 1:] |= q; inq[:-1, 1:] |= q; inq[1:, :-1] |= q; inq[:-1, :-1] |= q; drop = Vc & ~inq & chg; Vc &= ~drop
l2, n2 = ndi.label(Vc); Vc = l2 == (1 + int(np.argmax(ndi.sum(Vc, l2, range(1, n2 + 1)))))
Zc = np.where(chg & Vc, Q[0, ::st, ::st], Zb).astype(np.float32); Yc = np.where(chg & Vc, Q[1, ::st, ::st], Yb).astype(np.float32); Xc = np.where(chg & Vc, Q[2, ::st, ::st], Xb).astype(np.float32); Zc[~Vc] = -1; Yc[~Vc] = -1; Xc[~Vc] = -1
sameb = Vb & Vc & (Xc == Xb) & (Yc == Yb) & (Zc == Zb); same0 = V0 & Vc & (Xc == X0) & (Yc == Y0) & (Zc == Z0)
print('X5b nodes %d ; X5c nodes %d ; identical to X5b bit for bit %d ; changed position %d ; new %d ; removed %d ; identical to X5 bit for bit %d' % (Vb.sum(), Vc.sum(), sameb.sum(), (Vb & Vc & ~sameb).sum(), (Vc & ~Vb).sum(), (Vb & ~Vc).sum(), same0.sum()))
# check: in the old parts the new run gives the nodes of X5b again
m = oldpart & Vb & vn; d = np.sqrt((Q[0, ::st, ::st] - Zb) ** 2 + (Q[1, ::st, ::st] - Yb) ** 2 + (Q[2, ::st, ::st] - Xb) ** 2)[m]; chk = dict(nodes=int(m.sum()), max_distance_voxels=float(d.max()), q99=float(np.percentile(d, 99)), validity_differs=int((oldpart & (Vb != vn)).sum()))
print('old parts recomputed by the new run vs X5b:', chk)
def edges(Xa, Ya, Za, Va):
    G = np.stack([Za, Ya, Xa]).astype(np.float64); ex = np.linalg.norm(G[:, :, 1:] - G[:, :, :-1], axis=0) / st; vx = Va[:, 1:] & Va[:, :-1]; ey = np.linalg.norm(G[:, 1:] - G[:, :-1], axis=0) / st; vy = Va[1:] & Va[:-1]
    vq = Va[1:, 1:] & Va[:-1, 1:] & Va[1:, :-1] & Va[:-1, :-1]
    a1 = np.linalg.norm(np.cross((G[:, :-1, 1:] - G[:, :-1, :-1]).transpose(1, 2, 0), (G[:, 1:, :-1] - G[:, :-1, :-1]).transpose(1, 2, 0)), axis=-1); a2 = np.linalg.norm(np.cross((G[:, 1:, :-1] - G[:, 1:, 1:]).transpose(1, 2, 0), (G[:, :-1, 1:] - G[:, 1:, 1:]).transpose(1, 2, 0)), axis=-1)
    return ex, vx, ey, vy, float(((a1 + a2) / 2)[vq].sum() * (UM / 1000) ** 2), int(vq.sum())
def frac(ex, vx, ey, vy, t, m=None):
    mx = vx if m is None else vx & (m[:, 1:] | m[:, :-1]); my = vy if m is None else vy & (m[1:] | m[:-1]); e = np.r_[ex[mx], ey[my]]; return round(float((np.abs(e - 1) > t).mean()), 5) if e.size else None
ex, vx, ey, vy, area, nq = edges(Xc, Yc, Zc, Vc); exb, vxb, eyb, vyb, areab, nqb = edges(Xb, Yb, Zb, Vb); ex0, vx0, ey0, vy0, area0, nq0 = edges(X0, Y0, Z0, V0)
zone = np.load('/dev/shm/pommeret_fable0358_x5/keep/XJ_masks.npz')['zone'][::st, ::st]; movedn = ((np.abs(hsn) > 2) | bay) & newpart; q_ = lambda a_, m: [round(float(x), 4) for x in np.percentile(a_[m], [1, 5, 25, 50, 75, 95, 99])]
per = {}
for i in ids:
    p = lab == i; mm = movedn & p; ys, xs = np.nonzero(mm & Vc)
    per['part_%d' % i] = dict(bbox_chart_y0_y1_x0_x1=[int(ys.min() * st), int(ys.max() * st), int(xs.min() * st), int(xs.max() * st)], nodes_moved_more_than_2_voxels=int((mm & Vc).sum()), moved_mm2=round(float((mm & Vc).sum()) * (st * UM / 1000) ** 2, 2), reflattened_nodes=int((p & Vc).sum()),
                               moved_part_edges_beyond_10pct=dict(X5c=frac(ex, vx, ey, vy, .1, mm), X5b_same_nodes=frac(exb, vxb, eyb, vyb, .1, mm)), moved_part_edges_beyond_20pct=dict(X5c=frac(ex, vx, ey, vy, .2, mm), X5b_same_nodes=frac(exb, vxb, eyb, vyb, .2, mm)),
                               reflattened_edges_beyond_10pct=dict(X5c=frac(ex, vx, ey, vy, .1, p), X5b_same_nodes=frac(exb, vxb, eyb, vyb, .1, p)), reflattened_edges_beyond_20pct=dict(X5c=frac(ex, vx, ey, vy, .2, p), X5b_same_nodes=frac(exb, vxb, eyb, vyb, .2, p)))
audit = dict(mesh_nodes=list(Vc.shape), step_voxels=st, valid_nodes=int(Vc.sum()), quads=nq, nominal_mm2=round(nq * (st * UM / 1000) ** 2, 3), area3d_mm2=round(area, 3),
             edge_stretch_along_rows_q1_5_25_50_75_95_99=q_(ex, vx), edge_stretch_along_columns_q1_5_25_50_75_95_99=q_(ey, vy),
             frac_edges_outside_20pct=frac(ex, vx, ey, vy, .2), frac_edges_outside_10pct=frac(ex, vx, ey, vy, .1), frac_edges_outside_5pct=frac(ex, vx, ey, vy, .05),
             nodes_identical_to_X5b_bitwise=int(sameb.sum()), nodes_changed_position_vs_X5b=int((Vb & Vc & ~sameb).sum()), nodes_new_vs_X5b=int((Vc & ~Vb).sum()), nodes_removed_vs_X5b=int((Vb & ~Vc).sum()), nodes_identical_to_X5_bitwise=int(same0.sum()),
             old_parts_recomputed_vs_X5b=chk, new_parts=per,
             zone_X5_polygon_edges_beyond_10pct=dict(X5c=frac(ex, vx, ey, vy, .1, zone), X5b=frac(exb, vxb, eyb, vyb, .1, zone), X5=frac(ex0, vx0, ey0, vy0, .1, zone)), zone_X5_polygon_edges_beyond_20pct=dict(X5c=frac(ex, vx, ey, vy, .2, zone), X5b=frac(exb, vxb, eyb, vyb, .2, zone), X5=frac(ex0, vx0, ey0, vy0, .2, zone)),
             whole_mesh_X5b=dict(frac_edges_outside_10pct=frac(exb, vxb, eyb, vyb, .1), frac_edges_outside_20pct=frac(exb, vxb, eyb, vyb, .2), area3d_mm2=round(areab, 3)), whole_mesh_X5=dict(frac_edges_outside_10pct=frac(ex0, vx0, ey0, vy0, .1), frac_edges_outside_20pct=frac(ex0, vx0, ey0, vy0, .2), area3d_mm2=round(area0, 3)))
for c, A in (('x', Xc), ('y', Yc), ('z', Zc)): tifffile.imwrite(OUT + '/%s.tif' % c, A.astype(np.float32), compression='deflate')
meta = json.load(open(X5B + '/meta.json')); pts = np.stack([Xc[Vc], Yc[Vc], Zc[Vc]]); meta['uuid'] = meta['name'] = NAME; meta['bbox'] = [[float(pts[0].min()), float(pts[1].min()), float(pts[2].min())], [float(pts[0].max()), float(pts[1].max()), float(pts[2].max())]]; meta['area_cm2'] = round(area / 100, 4)
meta['note'] = os.environ.get('MESH_NOTE', 'Mesh X5c = the mesh PHerc0358_siteB_X5b with further local corrections decided on the CT alone (no ink input), re-flattened locally. ') + ' NOTE OF X5b: ' + meta.get('note', '')
meta['audit_X5b'] = meta.get('audit'); meta['audit'] = audit; meta['anatomy_certified'] = False
json.dump(meta, open(OUT + '/meta.json', 'w'), indent=1); json.dump(audit, open('private/mesh_X5c_audit.json', 'w'), indent=1); print(json.dumps(audit, indent=1))
np.save('keep/X5c_nodes_changed_vs_X5b.npy', (Vb & Vc & ~sameb) | (Vc & ~Vb) | (Vb & ~Vc)); np.save('keep/X5c_newpart_nodes.npy', newpart)
