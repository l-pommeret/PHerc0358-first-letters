"""w6_zone.py : signs, their measured extents, and the single area of at most 4 cm2 (measured in 3D on the mesh) that contains them whole.
Everything is computed from the Reader V3 consensus map and the mesh geometry. The only human input is the list SIGNS: which marks of the
map the readers (hellenists, blind readers) count as letters, each given by a search box on the chart; extents come from the map.
Outputs private/W6_signs_zone.json (signs, polygon, audits, rectangle checks)."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull
from w6lib import *
from metriclib import cells, summary, cellmask, polygon_mask, area3d_px, path_mm

TARGET_CM2 = 3.96           # the zone is grown until its 3D area reaches this value (kept under 4.00 on purpose), or until its outline is as close to another mark as to the enclosed signs
KGON = 6
KGONS = [6, 8]
# search boxes [y0, y1, x0, x1] on the W6 chart; 'n' = running number shown on the image; 'count' = in the hellenists' ten
SIGNS = [
    dict(n=1, row=1, box=[690, 1010, 2350, 2745], count=True),
    dict(n=2, row=2, box=[1340, 1500, 550, 910], count=True),
    dict(n=3, row=2, box=[1340, 1550, 925, 1130], count=True),
    dict(n=4, row=2, box=[1330, 1625, 1205, 1680], count=True),
    dict(n=5, row=2, box=[1335, 1555, 1855, 2025], count=True),
    dict(n=6, row=2, box=[1345, 1725, 2290, 2625], count=True),
    dict(n=7, row=3, box=[2000, 2330, 1150, 1300], count=True),
    dict(n=8, row=3, box=[1965, 2300, 1970, 2320], count=True),
    dict(n=9, row=3, box=[1940, 2300, 2405, 2690], count=True),
    dict(n=10, row=4, box=[2645, 2980, 2300, 2690], count=True),
    dict(n=11, row=4, box=[2635, 2885, 1430, 1550], count=False),
    # two further marks of the same rows, not numbered on the image, kept whole inside the area so that its outline cuts no mark
    dict(n=12, row=2, box=[1400, 1510, 390, 530], count=False),
    dict(n=13, row=4, box=[2650, 2820, 2710, 2830], count=False),
]


def sign_masks(cons, valid, thr=0.5, soft=0.42):
    lab, n = ndi.label(cons > thr); sl = ndi.find_objects(lab)
    labs, ns = ndi.label(cons > soft)
    out = []
    for s in SIGNS:
        y0, y1, x0, x1 = s['box']; ids = [i + 1 for i, b in enumerate(sl) if b[0].start >= y0 and b[0].stop <= y1 and b[1].start >= x0 and b[1].stop <= x1 and (lab[b] == i + 1).sum() >= 400]
        hard = np.isin(lab, ids)
        # soft extent: pixels above `soft` connected to the hard mask, limited to the search box enlarged by 40 px
        box = np.zeros(cons.shape, bool); box[max(0, y0 - 40):y1 + 40, max(0, x0 - 40):x1 + 40] = True
        sid = np.unique(labs[hard]); sid = sid[sid > 0]; softm = np.isin(labs, sid) & box
        ys, xs = np.nonzero(hard); hb = [int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1]
        ys, xs = np.nonzero(softm); sb = [int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1]
        out.append(dict(s, comps=len(ids), hard=hard, soft=softm, box05=hb, box_soft=sb, area_px=int(hard.sum()), mean=float(cons[hard].mean())))
    return out


def hull_pts(mask, pad):
    """convex hull (y, x) of a mask dilated by pad pixels (disk)."""
    ys, xs = np.nonzero(mask & ~ndi.binary_erosion(mask)); pts = np.stack([ys, xs], 1).astype(np.float64)
    h = pts[ConvexHull(pts).vertices]
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False); ring = np.stack([np.sin(ang), np.cos(ang)], 1) * pad
    p2 = (h[:, None, :] + ring[None]).reshape(-1, 2); return p2[ConvexHull(p2).vertices]


def poly_area(p):
    y, x = p[:, 0], p[:, 1]; return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def line_inter(p1, p2, p3, p4):
    d1 = p2 - p1; d2 = p4 - p3; den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9: return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den; return p1 + t * d1


def kgon(h, k):
    """greedy minimum-area enclosing k-gon of a convex polygon: repeatedly remove the edge whose removal adds the least area."""
    p = [np.array(v, float) for v in h]
    while len(p) > k:
        n = len(p); best = None
        for i in range(n):                       # remove edge (i, i+1): extend edges (i-1, i) and (i+1, i+2) to their intersection
            a, b, c, d = p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]
            q = line_inter(a, b, c, d)
            if q is None: continue
            if np.dot(q - b, b - a) <= 0 or np.dot(q - c, c - d) <= 0: continue     # intersection on the wrong side
            add = poly_area(np.array([b, q, c]))
            if best is None or add < best[0]: best = (add, i, q)
        if best is None: break
        _, i, q = best; n = len(p)
        newp = [p[j] for j in range(n) if j != i and j != (i + 1) % n]; pos = i if (i + 1) % n != 0 else 0
        idx = min(i, len(newp)) if (i + 1) % n != 0 else len(newp); newp.insert(idx, q); p = newp
    return np.array(p)


def min_rect(pts):
    """minimum-area enclosing rectangle of points (y, x): returns (area_px2, side_a, side_b, angle_deg)."""
    h = pts[ConvexHull(pts).vertices]; best = None
    for i in range(len(h)):
        e = h[(i + 1) % len(h)] - h[i]; t = np.arctan2(e[0], e[1]); c, s = np.cos(t), np.sin(t)
        u = h[:, 1] * c + h[:, 0] * s; v = -h[:, 1] * s + h[:, 0] * c; a = (u.max() - u.min()) * (v.max() - v.min())
        if best is None or a < best[0]: best = (float(a), float(u.max() - u.min()), float(v.max() - v.min()), float(np.degrees(t)))
    return best


if __name__ == '__main__':
    P, N, valid = geom(); H, W = valid.shape
    cons = np.nan_to_num(L('W6_cons_rv3tta'), nan=0.0)
    S = sign_masks(cons, valid)
    gs = np.load(B + 'keep/W6s_geom.npz'); support = gs['support'][:H, :W] & valid; gapw = gs['gapw'][:H, :W]; opn = gs['open'][:H, :W]
    t2 = np.load(B + 'keep/transported_W2.npz')['array']; w2dom = np.isfinite(t2[::2, ::2].astype(np.float32)); w2dom = np.kron(w2dom, np.ones((2, 2), bool))[:H, :W]
    w2dom = np.pad(w2dom, ((0, H - w2dom.shape[0]), (0, W - w2dom.shape[1]))) & valid
    c8 = cells(P, valid, 8, 2.0); c4 = cells(P, valid, 4, 0.0)
    res = dict(mesh=NAME, target_cm2=TARGET_CM2, signs=[])
    for s in S:
        y0, y1, x0, x1 = s['box05']; cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
        hmm = path_mm(P, (y0, cx), (y1, cx)); wmm = path_mm(P, (cy, x0), (cy, x1)); m = s['hard']
        ys, xs = np.nonzero(m); ctr = [float(P[2, ys, xs].mean()), float(P[1, ys, xs].mean()), float(P[0, ys, xs].mean())]
        res['signs'].append(dict(n=s['n'], row=s['row'], counted_in_the_ten=s['count'], components=s['comps'], box05=s['box05'], box_soft=s['box_soft'], height_px=y1 - y0, width_px=x1 - x0,
                                 height_mm=round(hmm, 2), width_mm=round(wmm, 2), ink_px=s['area_px'], ink_mm2=round(s['area_px'] * MM ** 2, 2), mean_response=round(s['mean'], 3),
                                 xyz_centre=[round(v) for v in ctr], on_measured_interface=round(float(support[m].mean()), 3), open_face_gap_ge5=round(float(((gapw >= 5) | opn)[m].mean()), 3),
                                 on_W2_domain=round(float(w2dom[m].mean()), 3), stretch_out10=summary(c8, cellmask(ndi.binary_dilation(m, iterations=12)))['frac_outside_10pct']))
        print(res['signs'][-1])
    # --- zone: convex k-gon around the convex hull of the soft extents of the marks, grown until its 3D area reaches the target
    from metriclib import area_map
    if not os.path.exists(B + 'keep/W6_areamap.npy'): np.save(B + 'keep/W6_areamap.npy', area_map(P, valid))
    A = np.load(B + 'keep/W6_areamap.npy')
    lab5, n5 = ndi.label(cons > 0.5); sz5 = ndi.sum(cons > 0.5, lab5, range(1, n5 + 1)); big = [i + 1 for i in range(n5) if sz5[i] >= 1500]
    allm = np.zeros((H, W), bool)
    for s in S: allm |= s['soft']
    others = np.isin(lab5, big) & ~ndi.binary_dilation(allm, iterations=2)          # marks of at least 1500 px that are not among the thirteen
    e_in = ndi.distance_transform_edt(~allm); e_out = ndi.distance_transform_edt(~others)
    for K in KGONS:
        lo, hi = 5.0, 400.0
        for it in range(16):
            pad = (lo + hi) / 2; pm = polygon_mask((H, W), kgon(hull_pts(allm, pad), K))
            if A[pm].sum() * MM ** 2 / 100 > TARGET_CM2: hi = pad
            else: lo = pad
        pad_area = lo
        # second limit: the outline must not come closer to a mark that is not one of the thirteen (inside or outside the area) than to the signs it encloses
        def clear(pad_):
            pm_ = polygon_mask((H, W), kgon(hull_pts(allm, pad_), K)); e_ = pm_ & ~ndi.binary_erosion(pm_, iterations=2); return float(e_in[e_].min()), float(e_out[e_].min())
        ci, co = clear(pad_area)
        if co < ci:
            lo, hi = 5.0, pad_area
            for it in range(14):
                pad = (lo + hi) / 2; ci, co = clear(pad)
                if co < ci: hi = pad
                else: lo = pad
        pad = lo; ci, co = clear(pad)
        poly = np.round(kgon(hull_pts(allm, pad), K), 1); pm = polygon_mask((H, W), poly); inval = int((pm & ~valid).sum())
        hm = polygon_mask((H, W), hull_pts(allm, 0.5)); edt = ndi.distance_transform_edt(pm)
        edge = pm & ~ndi.binary_erosion(pm, iterations=8); cut = [int(c) for c in big if (lab5[edge] == c).any()]
        sides = [round(path_mm(P, poly[i], poly[(i + 1) % len(poly)]), 2) for i in range(len(poly))]
        z = dict(vertices_yx=poly.tolist(), vertices_xyz=[[round(float(ndi.map_coordinates(P[c], [[np.clip(y, 0, H - 1)], [np.clip(x, 0, W - 1)]], order=1)[0]), 1) for c in (2, 1, 0)] for y, x in poly],
                 n_vertices=len(poly), side_lengths_mm=sides, margin_px=round(pad, 1), margin_mm=round(pad * MM, 3), margin_at_area_limit_mm=round(pad_area * MM, 3), outline_to_nearest_enclosed_sign_mm=round(ci * MM, 2), outline_to_nearest_other_mark_mm=round(co * MM, 2), nominal_cm2=round(float(pm.sum() * MM ** 2 / 100), 4),
                 area3d_cm2=round(float(A[pm].sum() * MM ** 2 / 100), 4), area3d_on_mesh_cm2=round(float(A[pm & valid].sum() * MM ** 2 / 100), 4), pixels_without_surface=inval, on_mesh_fraction=round(float(valid[pm].mean()), 5),
                 convex_hull_of_marks_cm2=round(float(A[hm].sum() * MM ** 2 / 100), 4), on_measured_interface=round(float(support[pm & valid].mean()), 4), on_W2_domain=round(float(w2dom[pm & valid].mean()), 4),
                 open_face_gap_ge5=round(float(((gapw >= 5) | opn)[pm & valid].mean()), 4),
                 min_distance_sign_to_outline_mm={str(s['n']): round(float(edt[s['soft']].min() * MM), 2) for s in S},
                 signs_whole_inside={str(s['n']): bool(pm[s['soft']].all()) for s in S}, marks_cut_by_outline=cut,
                 metric_cells_8px=summary(c8, cellmask(pm & valid, 8)), metric_mesh_quads_4px=summary(c4, cellmask(pm & valid, 4)),
                 metric_cells_8px_added_part=summary(c8, cellmask(pm & valid & ~w2dom, 8)), metric_cells_8px_W2_part=summary(c8, cellmask(pm & valid & w2dom, 8)))
        res['zone_K%d' % K] = z; print('zone K', K, json.dumps({k: v for k, v in z.items() if not k.startswith('metric')}))
        print(' metric 8px', z['metric_cells_8px']); print(' metric quads', z['metric_mesh_quads_4px']); print(' added part', z['metric_cells_8px_added_part']); print(' W2 part', z['metric_cells_8px_W2_part'])
    res['zone'] = res['zone_K%d' % KGON]
    # --- rectangles
    ten = np.zeros((H, W), bool); eleven = np.zeros((H, W), bool)
    for s in S:
        if s['n'] <= 11: eleven |= s['hard']
        if s['count']: ten |= s['hard']
    def rect_report(m, label):
        ys, xs = np.nonzero(m & ~ndi.binary_erosion(m)); pts = np.stack([ys, xs], 1).astype(float)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; rm = np.zeros((H, W), bool); rm[y0:y1, x0:x1] = True; a3, an = area3d_px(P, valid, rm); a3 += (rm & ~valid).sum() * MM ** 2
        mr = min_rect(pts)
        return dict(label=label, upright_px=[int(x1 - x0), int(y1 - y0)], upright_mm=[round((x1 - x0) * MM, 2), round((y1 - y0) * MM, 2)], upright_nominal_cm2=round((x1 - x0) * (y1 - y0) * MM ** 2 / 100, 4),
                    upright_area3d_cm2=round(a3 / 100, 4), rotated_min_nominal_cm2=round(mr[0] * MM ** 2 / 100, 4), rotated_sides_mm=[round(mr[1] * MM, 2), round(mr[2] * MM, 2)], rotated_angle_deg=round(mr[3], 2))
    res['rectangles'] = [rect_report(ten, 'smallest rectangles containing the ten signs (ink > 0.5, no margin)'), rect_report(eleven, 'same with sign 11')]
    rows234 = np.zeros((H, W), bool)
    for s in S:
        if s['row'] >= 2 and s['n'] <= 11: rows234 |= s['hard']
    res['rectangles'].append(rect_report(rows234, 'rows 2-4 only (signs 2-11, without sign 1)'))
    for r in res['rectangles']: print(r)
    res['whole_mesh_metric_cells_8px'] = summary(c8); res['whole_mesh_metric_quads_4px'] = summary(c4)
    res['whole_mesh_on_measured_interface'] = round(float(support[valid].mean()), 4)
    json.dump(res, open(B + 'private/W6_signs_zone.json', 'w'), indent=1)
    np.savez_compressed(B + 'keep/W6_masks.npz', support=support, w2dom=w2dom, zone=polygon_mask((H, W), np.array(res['zone']['vertices_yx'])),
                        **{'hard%d' % s['n']: s['hard'] for s in S}, **{'soft%d' % s['n']: s['soft'] for s in S})
    print('whole mesh', res['whole_mesh_metric_cells_8px'])
