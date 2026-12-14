"""x_zone.py TAG SIGNDEF.json OUT.json [SNAPTAG] : signs of the joined surface, their measured extents, and the single area of at most 4 cm2
(measured in 3D on the surface) that contains them whole. Adapted from w6_zone.py of fable0358_finale (same rules).
TAG = prefix of the maps (maps/TAG_cons_rv3tta.npz) and of the geometry (keep/TAG_meshchart.npz or keep/TAG_geom.npz).
SIGNDEF = list of dicts: n (number shown), row, box [y0, y1, x0, x1] (search box on the chart), zone (bool: must be whole inside the area),
numbered (bool: bracket and number on the image).  Extents come from the map (connected marks of the Reader V3 consensus above 0.5).
SNAPTAG = prefix of the per-pixel snapped geometry that carries `support` (measured interface) and of keep/SNAPTAG_labels.npz (source patch)."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull
from xlib import *
from metriclib import cells, summary, cellmask, polygon_mask, area3d_px, path_mm, area_map

TARGET_CM2 = float(os.environ.get('TARGET_CM2', 3.96)); TARGET_RECT = float(os.environ.get('TARGET_RECT', 3.99))   # the area is grown until its 3D area reaches this value (kept under 4.00 on purpose) ...
KGON = int(os.environ.get('KGON', 8))                    # ... or until its outline is as close to another mark as to the enclosed signs
MINMARK = 1500                                           # px: marks of the map counted as "other marks"


def sign_masks(SIGNS, cons, thr=0.5, soft=0.42):
    lab, n = ndi.label(cons > thr); sl = ndi.find_objects(lab); labs, ns = ndi.label(cons > soft); out = []
    for s in SIGNS:
        y0, y1, x0, x1 = s['box']; ids = [i + 1 for i, b in enumerate(sl) if b[0].start >= y0 and b[0].stop <= y1 and b[1].start >= x0 and b[1].stop <= x1 and (lab[b] == i + 1).sum() >= 400]
        hard = np.isin(lab, ids)
        if not hard.any(): print('NO MARK for sign', s['n'], s['box']); continue
        box = np.zeros(cons.shape, bool); box[max(0, y0 - 40):y1 + 40, max(0, x0 - 40):x1 + 40] = True
        sid = np.unique(labs[hard]); sid = sid[sid > 0]; softm = np.isin(labs, sid) & box
        ys, xs = np.nonzero(hard); hb = [int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1]
        ys, xs = np.nonzero(softm); sb = [int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1]
        out.append(dict(s, comps=len(ids), hard=hard, soft=softm, box05=hb, box_soft=sb, area_px=int(hard.sum()), mean=float(cons[hard].mean())))
    return out


def hull_pts(mask, pad):
    ys, xs = np.nonzero(mask & ~ndi.binary_erosion(mask)); pts = np.stack([ys, xs], 1).astype(np.float64); h = pts[ConvexHull(pts).vertices]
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
        for i in range(n):
            a, b, c, d = p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]; q = line_inter(a, b, c, d)
            if q is None: continue
            if np.dot(q - b, b - a) <= 0 or np.dot(q - c, c - d) <= 0: continue
            add = poly_area(np.array([b, q, c]))
            if best is None or add < best[0]: best = (add, i, q)
        if best is None: break
        _, i, q = best; n = len(p); newp = [p[j] for j in range(n) if j != i and j != (i + 1) % n]
        idx = min(i, len(newp)) if (i + 1) % n != 0 else len(newp); newp.insert(idx, q); p = newp
    return np.array(p)


def rect_poly(h, upright=False):
    """minimum-area enclosing rectangle of a convex polygon h ((y, x) vertices): 4 vertices (y, x). upright=True: sides parallel to the chart axes."""
    best = None; cand = [0.0] if upright else [np.arctan2(*(h[(i + 1) % len(h)] - h[i])) for i in range(len(h))]
    for t in cand:
        c, s = np.cos(t), np.sin(t); u = h[:, 1] * c + h[:, 0] * s; v = -h[:, 1] * s + h[:, 0] * c; a = (u.max() - u.min()) * (v.max() - v.min())
        if best is None or a < best[0]: best = (a, t, u.min(), u.max(), v.min(), v.max())
    a, t, u0, u1, v0, v1 = best; c, s = np.cos(t), np.sin(t)
    return np.array([[u * s + v * c, u * c - v * s] for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))])


def min_rect(pts):
    h = pts[ConvexHull(pts).vertices]; best = None
    for i in range(len(h)):
        e = h[(i + 1) % len(h)] - h[i]; t = np.arctan2(e[0], e[1]); c, s = np.cos(t), np.sin(t)
        u = h[:, 1] * c + h[:, 0] * s; v = -h[:, 1] * s + h[:, 0] * c; a = (u.max() - u.min()) * (v.max() - v.min())
        if best is None or a < best[0]: best = (float(a), float(u.max() - u.min()), float(v.max() - v.min()), float(np.degrees(t)))
    return best


if __name__ == '__main__':
    TAG = sys.argv[1]; SIGNS = json.load(open(sys.argv[2])); OUT = sys.argv[3]; SNAP = sys.argv[4] if len(sys.argv) > 4 else TAG
    P, N, valid = geom(TAG); H, W = valid.shape
    cons = np.nan_to_num(L(TAG + '_cons_rv3tta'), nan=0.0)[:H, :W]
    gs = np.load(B + 'keep/%s_geom.npz' % SNAP); support = gs['support'][:H, :W] & valid
    lb = np.load(B + 'keep/%s_labels.npz' % SNAP); src = lb['src'][:H, :W]
    S = sign_masks(SIGNS, cons)
    c8 = cells(P, valid, 8, 2.0); c4 = cells(P, valid, 4, 0.0)
    res = dict(surface=TAG, target_cm2=TARGET_CM2, signs=[])
    for s in S:
        y0, y1, x0, x1 = s['box05']; cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
        hmm = path_mm(P, (y0, cx), (y1, cx)); wmm = path_mm(P, (cy, x0), (cy, x1)); m = s['hard']
        ys, xs = np.nonzero(m); ctr = [float(P[2, ys, xs].mean()), float(P[1, ys, xs].mean()), float(P[0, ys, xs].mean())]
        res['signs'].append(dict(n=s['n'], row=s['row'], numbered=s.get('numbered', True), in_zone=s.get('zone', True), components=s['comps'], box05=s['box05'], box_soft=s['box_soft'], height_px=y1 - y0, width_px=x1 - x0,
                                 height_mm=round(hmm, 2), width_mm=round(wmm, 2), ink_px=s['area_px'], ink_mm2=round(s['area_px'] * MM ** 2, 2), mean_response=round(s['mean'], 3),
                                 xyz_centre=[round(v) for v in ctr], on_measured_interface=round(float(support[m].mean()), 3),
                                 patch={1: 'W5', 2: 'flank', 3: 'hinge strip', 0: '?'}[int(np.bincount(src[m], minlength=4).argmax())],
                                 share_W5_flank_hinge=[round(float((src[m] == k).mean()), 3) for k in (1, 2, 3)],
                                 stretch_out10=summary(c8, cellmask(ndi.binary_dilation(m, iterations=12)))['frac_outside_10pct']))
        print({k: v for k, v in res['signs'][-1].items()})
    ap = B + 'keep/%s_areamap.npy' % TAG
    if not os.path.exists(ap): np.save(ap, area_map(P, valid))
    A = np.load(ap)
    lab5, n5 = ndi.label(cons > 0.5); sz5 = ndi.sum(cons > 0.5, lab5, range(1, n5 + 1)); big = [i + 1 for i in range(n5) if sz5[i] >= MINMARK]
    allm = np.zeros((H, W), bool)
    for s in S:
        if s.get('zone', True): allm |= s['soft']
    others = np.isin(lab5, big) & ~ndi.binary_dilation(allm, iterations=2)
    e_in = ndi.distance_transform_edt(~allm); e_out = ndi.distance_transform_edt(~others)
    hull0 = hull_pts(allm, 0.5); res['hull_nominal_cm2'] = round(float(poly_area(hull0) * MM ** 2 / 100), 4)
    for K in sorted({4, 6, 8, 10, KGON}):
        def P_(pad): return rect_poly(hull_pts(allm, pad), upright=bool(int(os.environ.get('UPRIGHT', 0)))) if K == 4 else kgon(hull_pts(allm, pad), K)
        TARGET_CM2 = TARGET_RECT if K == 4 else float(os.environ.get('TARGET_CM2', 3.96))
        if A[polygon_mask((H, W), P_(2.0))].sum() * MM ** 2 / 100 > TARGET_CM2:
            print('K', K, ': the enclosing polygon exceeds the target even without margin: %.4f cm2' % (A[polygon_mask((H, W), P_(2.0))].sum() * MM ** 2 / 100)); continue
        lo, hi = 2.0, 400.0
        for it in range(16):
            pad = (lo + hi) / 2
            if A[polygon_mask((H, W), P_(pad))].sum() * MM ** 2 / 100 > TARGET_CM2: hi = pad
            else: lo = pad
        pad_area = lo
        def clear(pad_):
            pm_ = polygon_mask((H, W), P_(pad_)); e_ = pm_ & ~ndi.binary_erosion(pm_, iterations=2); return float(e_in[e_].min()), float(e_out[e_].min())
        ci, co = clear(pad_area)
        if co < ci:
            lo, hi = 2.0, pad_area
            for it in range(14):
                pad = (lo + hi) / 2; ci, co = clear(pad)
                if co < ci: hi = pad
                else: lo = pad
        pad = lo; ci, co = clear(pad)
        poly = np.round(P_(pad), 1); pm = polygon_mask((H, W), poly); inval = int((pm & ~valid).sum())
        hm = polygon_mask((H, W), hull0); edt = ndi.distance_transform_edt(pm)
        edge = pm & ~ndi.binary_erosion(pm, iterations=8); cut = [int(c) for c in big if (lab5[edge] == c).any()]
        inside_other = [int(c) for c in big if (lab5[pm & others] == c).any()]
        sides = [round(path_mm(P, np.clip(poly[i], 0, [H - 1, W - 1]), np.clip(poly[(i + 1) % len(poly)], 0, [H - 1, W - 1])), 2) for i in range(len(poly))]
        z = dict(vertices_yx=poly.tolist(), vertices_xyz=[[round(float(ndi.map_coordinates(P[c], [[np.clip(y, 0, H - 1)], [np.clip(x, 0, W - 1)]], order=1)[0]), 1) for c in (2, 1, 0)] for y, x in poly],
                 n_vertices=len(poly), side_lengths_mm=sides, margin_px=round(pad, 1), margin_mm=round(pad * MM, 3), margin_at_area_limit_mm=round(pad_area * MM, 3), outline_to_nearest_enclosed_sign_mm=round(ci * MM, 2),
                 outline_to_nearest_other_mark_mm=round(co * MM, 2), nominal_cm2=round(float(pm.sum() * MM ** 2 / 100), 4),
                 area3d_cm2=round(float(A[pm].sum() * MM ** 2 / 100), 4), area3d_on_mesh_cm2=round(float(A[pm & valid].sum() * MM ** 2 / 100), 4), pixels_without_surface=inval, on_mesh_fraction=round(float(valid[pm].mean()), 5),
                 convex_hull_of_marks_cm2=round(float(A[hm].sum() * MM ** 2 / 100), 4), on_measured_interface=round(float(support[pm & valid].mean()), 4),
                 share_W5_flank_hinge=[round(float((src[pm & valid] == k).mean()), 4) for k in (1, 2, 3)],
                 min_distance_sign_to_outline_mm={str(s['n']): round(float(edt[s['soft']].min() * MM), 2) for s in S if s.get('zone', True)},
                 signs_whole_inside={str(s['n']): bool(pm[s['soft']].all()) for s in S}, marks_cut_by_outline=cut, other_marks_inside=len(inside_other),
                 metric_cells_8px=summary(c8, cellmask(pm & valid, 8)), metric_mesh_quads_4px=summary(c4, cellmask(pm & valid, 4)),
                 metric_cells_8px_W5=summary(c8, cellmask(pm & valid & (src == 1), 8)), metric_cells_8px_flank=summary(c8, cellmask(pm & valid & (src == 2), 8)),
                 metric_cells_8px_hinge=summary(c8, cellmask(pm & valid & (src == 3), 8)))
        res['zone_K%d' % K] = z; print('zone K', K, json.dumps({k: v for k, v in z.items() if not k.startswith('metric')}))
        for k in ('metric_cells_8px', 'metric_cells_8px_W5', 'metric_cells_8px_flank', 'metric_cells_8px_hinge'):
            mm_ = z[k]; print('  ', k, {kk: mm_.get(kk) for kk in ('cells', 'nominal_mm2', 'area3d_mm2', 'frac_outside_20pct', 'frac_outside_10pct')})
    if 'zone_K%d' % KGON in res: res['zone'] = res['zone_K%d' % KGON]
    # --- rectangles around the signs of the area (ink > 0.5, no margin)
    zs = np.zeros((H, W), bool)
    for s in S:
        if s.get('zone', True): zs |= s['hard']
    def rect_report(m, label):
        ys, xs = np.nonzero(m & ~ndi.binary_erosion(m)); pts = np.stack([ys, xs], 1).astype(float)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; rm = np.zeros((H, W), bool); rm[y0:y1, x0:x1] = True; a3 = float(A[rm].sum() * MM ** 2); mr = min_rect(pts)
        return dict(label=label, upright_px=[int(x1 - x0), int(y1 - y0)], upright_mm=[round((x1 - x0) * MM, 2), round((y1 - y0) * MM, 2)], upright_nominal_cm2=round((x1 - x0) * (y1 - y0) * MM ** 2 / 100, 4),
                    upright_area3d_cm2=round(a3 / 100, 4), rotated_min_nominal_cm2=round(mr[0] * MM ** 2 / 100, 4), rotated_sides_mm=[round(mr[1] * MM, 2), round(mr[2] * MM, 2)], rotated_angle_deg=round(mr[3], 2))
    res['rectangles'] = [rect_report(zs, 'smallest rectangles containing the signs of the area (ink > 0.5, no margin)')]
    num = np.zeros((H, W), bool)
    for s in S:
        if s.get('zone', True) and s.get('numbered', True): num |= s['hard']
    res['rectangles'].append(rect_report(num, 'same, numbered signs only'))
    for r in res['rectangles']: print(r)
    res['whole_surface_metric_cells_8px'] = summary(c8); res['whole_surface_on_measured_interface'] = round(float(support[valid].mean()), 4)
    json.dump(res, open(OUT, 'w'), indent=1)
    if 'zone' in res:
        np.savez_compressed(B + 'keep/%s_masks.npz' % TAG, support=support, src=src, zone=polygon_mask((H, W), np.array(res['zone']['vertices_yx'])),
                            **{'hard%d' % s['n']: s['hard'] for s in S}, **{'soft%d' % s['n']: s['soft'] for s in S})
    print('whole surface', res['whole_surface_metric_cells_8px'])
