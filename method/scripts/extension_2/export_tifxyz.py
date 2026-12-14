"""export_tifxyz.py PREFIX_geo.npz OUTDIR NAME [--status 1,2,5] : tifxyz mesh (x.tif, y.tif, z.tif, meta.json ; node step 4 px = 4 voxels) of a global canvas.
Node (i, j) = canvas pixel (4 i, 4 j) = chart pixel of X5b (4 i + Y0, 4 j + X0), cropped to the bounding box of the kept pixels (offsets in meta.json).
A node is valid when the canvas pixel is kept; positions are the canvas positions (those of X5b on the old chart)."""
import sys, os, json, argparse
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
ap = argparse.ArgumentParser(); ap.add_argument('geo'); ap.add_argument('outdir'); ap.add_argument('name'); ap.add_argument('--status', default='1,2,5'); ap.add_argument('--note', default=''); a = ap.parse_args()
g = np.load(a.geo); P = g['P']; status = g['status']; Y0, Y1, X0, X1 = [int(t) for t in g['win']]; keep = np.isin(status, [int(t) for t in a.status.split(',')]) & np.isfinite(P[0])
ys, xs = np.nonzero(keep); i0, i1 = ys.min() // 4, ys.max() // 4 + 1; j0, j1 = xs.min() // 4, xs.max() // 4 + 1
sub = (slice(i0 * 4, i1 * 4, 4), slice(j0 * 4, j1 * 4, 4)); V = keep[sub]; Pn = P[(slice(None),) + sub].copy(); Pn[:, ~V] = -1
d = os.path.join(a.outdir, a.name + '.tifxyz'); os.makedirs(d, exist_ok=True)
for nm, arr in zip('zyx', Pn): tifffile.imwrite(os.path.join(d, nm + '.tif'), arr.astype(np.float32))
# audit: edge stretch
def stretch(ax):
    s0 = [slice(None)] * 2; s1 = [slice(None)] * 2; s0[ax] = slice(0, -1); s1[ax] = slice(1, None); both = V[tuple(s0)] & V[tuple(s1)]
    L = np.linalg.norm(Pn[(slice(None),) + tuple(s1)] - Pn[(slice(None),) + tuple(s0)], axis=0)[both] / 4.0; return L
Lr, Lc = stretch(1), stretch(0); allL = np.r_[Lr, Lc]; st = status[sub]
quads = V[:-1, :-1] & V[:-1, 1:] & V[1:, :-1] & V[1:, 1:]
def tri_area(p0, p1, p2): return 0.5 * np.linalg.norm(np.cross((p1 - p0).transpose(1, 2, 0), (p2 - p0).transpose(1, 2, 0)), axis=-1)
A = (tri_area(Pn[:, :-1, :-1], Pn[:, :-1, 1:], Pn[:, 1:, :-1]) + tri_area(Pn[:, 1:, 1:], Pn[:, 1:, :-1], Pn[:, :-1, 1:]))[quads].sum() * MM2
new = np.isin(st, [2, 3, 5]) & V; nb = lambda ax: None
meta = dict(format='tifxyz', type='seg', uuid=a.name, name=a.name, scale=[0.25, 0.25], voxelsize=9.362, scroll_source='PHerc0358', volume='20250821151737', target_volume='20250821151737-9.362um-1.2m-113keV-masked.zarr',
            coordinate_system='native XYZ voxels, level 0', bbox=[[float(Pn[2][V].min()), float(Pn[1][V].min()), float(Pn[0][V].min())], [float(Pn[2][V].max()), float(Pn[1][V].max()), float(Pn[0][V].max())]],
            area_cm2=round(float(A) / 100, 4), anatomy_certified=False, node_ij_to_X5b_chart_px='y = 4 i + %d ; x = 4 j + %d' % (i0 * 4 + Y0, j0 * 4 + X0), note=a.note,
            audit=dict(mesh_nodes=list(V.shape), valid_nodes=int(V.sum()), nodes_old_chart_X5b=int(((st == 1) & V).sum()), nodes_new=int(new.sum()), area3d_mm2=round(float(A), 2), frac_edges_outside_10pct=round(float((np.abs(allL - 1) > .1).mean()), 5), frac_edges_outside_20pct=round(float((np.abs(allL - 1) > .2).mean()), 5),
                       edge_stretch_rows_q5_50_95=[round(float(t), 4) for t in np.percentile(Lr, [5, 50, 95])], edge_stretch_columns_q5_50_95=[round(float(t), 4) for t in np.percentile(Lc, [5, 50, 95])]))
# stretch on the new part only
for nm, ax in (('rows', 1), ('columns', 0)):
    s0 = [slice(None)] * 2; s1 = [slice(None)] * 2; s0[ax] = slice(0, -1); s1[ax] = slice(1, None); both = V[tuple(s0)] & V[tuple(s1)] & (new[tuple(s0)] | new[tuple(s1)])
    L = np.linalg.norm(Pn[(slice(None),) + tuple(s1)] - Pn[(slice(None),) + tuple(s0)], axis=0)[both] / 4.0
    meta['audit']['new_part_edges_%s_outside_10pct' % nm] = round(float((np.abs(L - 1) > .1).mean()), 4); meta['audit']['new_part_edges_%s_outside_20pct' % nm] = round(float((np.abs(L - 1) > .2).mean()), 4); meta['audit']['new_part_edge_stretch_%s_median' % nm] = round(float(np.median(L)), 4)
json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'), indent=1); print(json.dumps(meta['audit']))
