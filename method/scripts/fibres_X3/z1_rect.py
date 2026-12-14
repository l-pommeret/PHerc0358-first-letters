"""z1_rect.py TAG SNAPTAG [target_cm2=3.99] : the single area as an UPRIGHT RECTANGLE (sides parallel to the rows of writing and to the papyrus fibres of the chart).
Computed, not drawn: bounding box of the strokes (Reader V3 consensus > 0.5) of the signs of the area listed in private/TAG_signs_zone.json, each side then moved
outwards by the same margin m, the largest for which the 3-D area of the rectangle (sum of the area element of the mesh; pixels off the mesh at nominal size)
stays under the target.  A side is never moved closer to a mark left outside than to the sign it encloses (it stops midway).
Rewrites the 'zone' entry of the json (the polygons found by x_zone.py stay under zone_K*), and the zone mask of keep/TAG_masks.npz."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from xlib import *
from metriclib import cells, summary, cellmask, polygon_mask, path_mm
ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]; TAG, SNAP = ARGS[0], ARGS[1]; TARGET = float(ARGS[2]) if len(ARGS) > 2 else 3.99
P, N, valid = geom(TAG); H, W = valid.shape; cons = np.nan_to_num(L(TAG + '_cons_rv3tta'), nan=0.0)[:H, :W]; A = np.load(B + 'keep/%s_areamap.npy' % TAG)
jf = B + 'private/%s_signs_zone.json' % TAG; res = json.load(open(jf)); M = dict(np.load(B + 'keep/%s_masks.npz' % TAG)); S = [s for s in res['signs'] if s.get('in_zone', True)]
hard = np.zeros((H, W), bool); soft = np.zeros((H, W), bool)
for s in S: hard |= M['hard%d' % s['n']]; soft |= M['soft%d' % s['n']]
lab5, n5 = ndi.label(cons > 0.5); sz5 = ndi.sum(cons > 0.5, lab5, range(1, n5 + 1)); big = [i + 1 for i in range(n5) if sz5[i] >= 1500]; others = np.isin(lab5, big) & ~ndi.binary_dilation(soft, iterations=2)
# ---- orientation of the rectangle: the one that minimises the box of the strokes (scan of +-3 deg), or 0 with --upright
by, bx = np.nonzero(hard & ~ndi.binary_erosion(hard)); oy, ox = np.nonzero(others)
def box(th):
    c, s_ = np.cos(np.radians(th)), np.sin(np.radians(th)); u = bx * c + by * s_; v = -bx * s_ + by * c; return u.min(), u.max() + 1, v.min(), v.max() + 1
ths = [0.0] if '--upright' in sys.argv else np.arange(-3, 3.001, 0.05); TH = float(min(ths, key=lambda t: (box(t)[1] - box(t)[0]) * (box(t)[3] - box(t)[2])))
c_, s_ = np.cos(np.radians(TH)), np.sin(np.radians(TH)); u0, u1, v0, v1 = box(TH); b = dict(top=v0, bottom=v1, left=u0, right=u1); ou = ox * c_ + oy * s_; ov = -ox * s_ + oy * c_
inx = (ou >= u0) & (ou < u1); iny = (ov >= v0) & (ov < v1)
room = dict(left=float((u0 - ou[iny & (ou < u0)]).min()) if (iny & (ou < u0)).any() else 1e9, right=float((ou[iny & (ou >= u1)] - u1 + 1).min()) if (iny & (ou >= u1)).any() else 1e9,
            top=float((v0 - ov[inx & (ov < v0)]).min()) if (inx & (ov < v0)).any() else 1e9, bottom=float((ov[inx & (ov >= v1)] - v1 + 1).min()) if (inx & (ov >= v1)).any() else 1e9)
def rect(m):
    mm = {k: min(m, room[k] / 2.0) for k in room}; a0_, a1_, b0_, b1_ = v0 - mm['top'], v1 + mm['bottom'], u0 - mm['left'], u1 + mm['right']
    return np.array([[u * s_ + v * c_, u * c_ - v * s_] for u, v in ((b0_, a0_), (b1_, a0_), (b1_, a1_), (b0_, a1_))]), mm
def area(poly): return float(A[polygon_mask((H, W), poly)].sum() * MM ** 2 / 100)
a0 = area(rect(0.0)[0]); print('rotation %.2f deg ;' % TH, 'rectangle of the strokes, no margin: %.2f x %.2f mm, 3-D area %.4f cm2 ; room before the nearest outside mark (px): %s' % ((b['right'] - b['left']) * MM, (b['bottom'] - b['top']) * MM, a0, {k: (round(v, 1) if v < 1e8 else None) for k, v in room.items()}))
if a0 > TARGET: print('THE RECTANGLE OF THE STROKES ALONE EXCEEDS THE TARGET (%.4f > %.2f cm2): no rectangle of this orientation' % (a0, TARGET)); res['zone_rectangle_upright_strokes_only_cm2_3d' if '--upright' in sys.argv else 'zone_rectangle_strokes_only_cm2_3d'] = round(a0, 4); json.dump(res, open(jf, 'w'), indent=1); sys.exit()
lo, hi = 0.0, 200.0
for it in range(24):
    m = (lo + hi) / 2
    if area(rect(m)[0]) > TARGET: hi = m
    else: lo = m
poly, mm = rect(lo); poly = np.round(poly, 1); pm = polygon_mask((H, W), poly); c8 = cells(P, valid, 8, 2.0); c4 = cells(P, valid, 4, 0.0); gs = np.load(B + 'keep/%s_geom.npz' % SNAP); support = gs['support'][:H, :W] & valid; src = np.load(B + 'keep/%s_labels.npz' % SNAP)['src'][:H, :W]
edt = ndi.distance_transform_edt(pm); e_in = ndi.distance_transform_edt(~hard); e_out = ndi.distance_transform_edt(~others); edge = pm & ~ndi.binary_erosion(pm, iterations=2)
cut = [int(c) for c in big if (lab5[pm] == c).any() and (lab5[~pm] == c).any()]; inside_other = [int(c) for c in big if (lab5[pm & others] == c).any()]
sides = [round(path_mm(P, np.clip(poly[i], 0, [H - 1, W - 1]), np.clip(poly[(i + 1) % 4], 0, [H - 1, W - 1])), 2) for i in range(4)]
z = dict(shape='rectangle', rotation_deg=round(TH, 2), vertices_yx=poly.tolist(), vertices_xyz=[[round(float(ndi.map_coordinates(P[c], [[np.clip(y, 0, H - 1)], [np.clip(x, 0, W - 1)]], order=1)[0]), 1) for c in (2, 1, 0)] for y, x in poly],
         n_vertices=4, side_lengths_mm=sides, sides_nominal_mm=[round(float(np.linalg.norm(poly[1] - poly[0])) * MM, 2), round(float(np.linalg.norm(poly[2] - poly[1])) * MM, 2)], margin_px=round(lo, 1), margin_mm=round(lo * MM, 3),
         margins_mm_top_bottom_left_right=[round(mm[k] * MM, 3) for k in ('top', 'bottom', 'left', 'right')], rectangle_of_strokes_no_margin_cm2_3d=round(a0, 4), rectangle_of_strokes_mm=[round(float(b['right'] - b['left']) * MM, 2), round(float(b['bottom'] - b['top']) * MM, 2)],
         outline_to_nearest_enclosed_sign_mm=round(float(e_in[edge].min() * MM), 3), outline_to_nearest_other_mark_mm=round(float(e_out[edge].min() * MM), 3), nominal_cm2=round(float(pm.sum() * MM ** 2 / 100), 4),
         area3d_cm2=round(area(poly), 4), area3d_on_mesh_cm2=round(float(A[pm & valid].sum() * MM ** 2 / 100), 4), pixels_without_surface=int((pm & ~valid).sum()), on_mesh_fraction=round(float(valid[pm].mean()), 5),
         on_measured_interface=round(float(support[pm & valid].mean()), 4), share_W5_flank_hinge=[round(float((src[pm & valid] == k).mean()), 4) for k in (1, 2, 3)],
         min_distance_sign_to_outline_mm={str(s['n']): round(float(edt[M['hard%d' % s['n']]].min() * MM), 3) for s in S}, signs_whole_inside={str(s['n']): bool(pm[M['hard%d' % s['n']]].all()) for s in S},
         halo_0p42_whole_inside={str(s['n']): bool(pm[M['soft%d' % s['n']]].all()) for s in S}, marks_cut_by_outline=cut, other_marks_inside=len(inside_other),
         metric_cells_8px=summary(c8, cellmask(pm & valid, 8)), metric_mesh_quads_4px=summary(c4, cellmask(pm & valid, 4)), metric_cells_8px_W5=summary(c8, cellmask(pm & valid & (src == 1), 8)),
         metric_cells_8px_flank=summary(c8, cellmask(pm & valid & (src == 2), 8)))
KEY = 'zone_rectangle_upright' if '--upright' in sys.argv else 'zone_rectangle'; res[KEY] = z
if '--set' in sys.argv: res['zone'] = z
res['zone_rectangle_note'] = 'rectangles computed by z1_rect.py'; res['target_rect_cm2'] = TARGET; json.dump(res, open(jf, 'w'), indent=1)
if '--set' in sys.argv: M['zone'] = pm; np.savez_compressed(B + 'keep/%s_masks.npz' % TAG, **M)
print(json.dumps({k: v for k, v in z.items() if not k.startswith('metric')})); 
for k in ('metric_cells_8px', 'metric_cells_8px_W5', 'metric_cells_8px_flank', 'metric_mesh_quads_4px'): print(k, {kk: z[k].get(kk) for kk in ('cells', 'nominal_mm2', 'area3d_mm2', 'frac_outside_20pct', 'frac_outside_10pct', 'frac_outside_5pct', 'stretch_along_rows_q1_5_50_95_99', 'stretch_along_columns_q1_5_50_95_99', 'shear_deg_q50_90_99')})
