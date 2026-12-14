"""marks.py PREFIX OUT.json [--ref cons_rv3tta] [--min 0.25] : marks of the reference map above 0.5 on the NEW part of a global canvas (status >= 2),
with the controls written before looking at the result:
 C1 size      : area >= 0.5 mm2 above 0.5 and largest dimension >= 1.0 mm
 C2 controls  : < 10 % of its pixels above 0.5 in inverted plane order AND in permuted planes
 C3 depth     : >= 60 % of its pixels still above 0.5 when the 17 planes are shifted by -2 and by +2 voxels (the response holds through the face)
 C4 exposure  : >= 50 % of its pixels on a face in the air (open or thin air), i.e. not under a lamella in contact
 C5 readers   : at least one other frozen reader (tube384, u3d256, TRACE) above 0.5 on >= 30 % of its pixels, its own inverted-order control < 10 %
 C6 surface   : on the part linked to the old chart without tear (status 2)
`established` = all six (an ink mark of the followed face ; NOT a letter reading)."""
import sys, os, json, argparse
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
ap = argparse.ArgumentParser(); ap.add_argument('prefix'); ap.add_argument('out'); ap.add_argument('--ref', default='cons_rv3tta'); ap.add_argument('--min', type=float, default=0.25); ap.add_argument('--all', action='store_true'); a = ap.parse_args()
ROWS = {-2: -950, -1: -300, 0: 350, 1: 1000, 2: 1602, 3: 2275, 4: 2931, 5: 3581, 6: 4231, 7: 4881}
g = np.load(a.prefix + '_geo.npz'); valid = g['valid']; status = g['status']; expo = g['expo']; P = g['P']; Y0, Y1, X0, X1 = [int(t) for t in g['win']]
L = lambda s: np.load(f'{a.prefix}_{s}.npz')['array'].astype(np.float32) if os.path.exists(f'{a.prefix}_{s}.npz') else None
ref = L(a.ref)
if ref is None: a.ref = 'rv3_o+00_reverse'; ref = L(a.ref)
maps = {k: L(k) for k in ['rv3_o+00_reverse', 'rv3_o+00_forward', 'rv3_o+00_reverse_shuffle', 'rv3_o-02_reverse', 'rv3_o+02_reverse', 'rv3_o-04_reverse', 'rv3_o+04_reverse', 'tube_o+00_reverse', 'tube_o+00_forward', 'u3d_o+00_reverse', 'u3d_o+00_forward', 'trace_o+00_reverse', 'trace_o+00_forward']}
where = valid if a.all else (status >= 2); bw = (np.nan_to_num(ref, nan=0) > 0.5) & valid
lab, n = ndi.label(bw); sl = ndi.find_objects(lab); out = []; edge = ndi.distance_transform_edt(valid)
for i, s in enumerate(sl):
    m = lab[s] == i + 1; area = m.sum() * MM2
    if area < a.min: continue
    frac_new = float(where[s][m].mean())
    if frac_new < 0.5: continue
    ys, xs = np.nonzero(m); y0, y1, x0, x1 = s[0].start + Y0, s[0].stop + Y0, s[1].start + X0, s[1].stop + X0; cy, cx = ys.mean() + s[0].start, xs.mean() + s[1].start
    fr = lambda k: (None if maps[k] is None else float(np.nan_to_num(maps[k][s][m], nan=0).__gt__(0.5).mean())); mean = lambda k: (None if maps[k] is None else float(np.nanmean(maps[k][s][m])))
    e = expo[s][m]; st = status[s][m]; p = P[:, int(cy), int(cx)]
    if not np.isfinite(p[0]): yy_, xx_ = ys + s[0].start, xs + s[1].start; p = np.nanmean(P[:, yy_, xx_], axis=1)
    row = min(ROWS, key=lambda r: abs(ROWS[r] - (cy + Y0)))
    d = dict(n=len(out) + 1, box_chart_px_y0_y1_x0_x1=[y0, y1, x0, x1], height_mm=round((y1 - y0) * MM, 2), width_mm=round((x1 - x0) * MM, 2), area_mm2=round(float(area), 2), xyz=[int(round(p[2])), int(round(p[1])), int(round(p[0]))],
             nearest_row=row, offset_from_row_centre_mm=round((cy + Y0 - ROWS[row]) * MM, 2), ref_mean=round(float(np.nanmean(ref[s][m])), 3), ref_max=round(float(np.nanmax(ref[s][m])), 3),
             frac_inverted=fr('rv3_o+00_forward'), frac_permuted=fr('rv3_o+00_reverse_shuffle'), frac_m2=fr('rv3_o-02_reverse'), frac_p2=fr('rv3_o+02_reverse'), frac_m4=fr('rv3_o-04_reverse'), frac_p4=fr('rv3_o+04_reverse'),
             tube=fr('tube_o+00_reverse'), tube_inv=fr('tube_o+00_forward'), u3d=fr('u3d_o+00_reverse'), u3d_inv=fr('u3d_o+00_forward'), trace=fr('trace_o+00_reverse'), trace_inv=fr('trace_o+00_forward'),
             open=float((e == 3).mean()), thin=float((e == 2).mean()), joint=float((e == 1).mean()), contact=float((e == 0).mean()), frac_linked=float(np.isin(st, (2, 3, 5)).mean()), frac_carried=float(np.isin(st, (3, 4)).mean()), frac_far_unverified=float((st == 6).mean()), frac_far_failed=float((st == 7).mean()), frac_old=float((st == 1).mean()), min_dist_to_edge_mm=round(float(edge[s][m].min()) * MM, 2))
    c = {}
    c['C1'] = bool(area >= 0.5 and max(y1 - y0, x1 - x0) * MM >= 1.0)
    c['C2'] = None if d['frac_inverted'] is None or d['frac_permuted'] is None else bool(d['frac_inverted'] < 0.10 and d['frac_permuted'] < 0.10)
    c['C3'] = None if d['frac_m2'] is None else bool(d['frac_m2'] >= 0.6 and d['frac_p2'] >= 0.6)
    c['C4'] = bool(d['open'] + d['thin'] >= 0.5)
    oth = [(d[k], d[k + '_inv']) for k in ('tube', 'u3d', 'trace') if d[k] is not None]
    c['C5'] = None if not oth else bool(any(v >= 0.30 and (iv is None or iv < 0.10) for v, iv in oth))
    c['C6'] = bool(d['frac_linked'] + d['frac_old'] >= 0.9)
    d['checks'] = c; d['established'] = bool(all(v is True for v in c.values())); d['failed'] = [k for k, v in c.items() if v is False]; d['not_run'] = [k for k, v in c.items() if v is None]
    out.append(d)
out.sort(key=lambda d: -d['area_mm2'])
for i, d in enumerate(out): d['n'] = i + 1
json.dump(dict(reference=a.ref, n_marks=len(out), marks=out), open(a.out, 'w'), indent=1)
print('%d marks >= %.2f mm2 on the new part (reference %s)' % (len(out), a.min, a.ref))
for d in out[:60]:
    f2 = lambda v: '  - ' if v is None else '%3.0f%%' % (100 * v)
    print('%3d row %2d %+5.1fmm  %4.2f x %4.2f mm %5.2f mm2  ref %.2f  inv %s perm %s  -2 %s +2 %s  tube %s u3d %s trace %s  air %3.0f%% linked %3.0f%%  %s  xyz %s box %s' % (d['n'], d['nearest_row'], d['offset_from_row_centre_mm'], d['height_mm'], d['width_mm'], d['area_mm2'], d['ref_mean'], f2(d['frac_inverted']), f2(d['frac_permuted']), f2(d['frac_m2']), f2(d['frac_p2']), f2(d['tube']), f2(d['u3d']), f2(d['trace']), 100 * (d['open'] + d['thin']), 100 * d['frac_linked'], 'ESTABLISHED' if d['established'] else 'fails ' + ','.join(d['failed']) + (' (not run ' + ','.join(d['not_run']) + ')' if d['not_run'] else ''), d['xyz'], d['box_chart_px_y0_y1_x0_x1']))
