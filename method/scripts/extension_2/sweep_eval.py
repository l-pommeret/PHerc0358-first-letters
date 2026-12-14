"""sweep_eval.py NAME TAG : depth profile of Reader V3 on the marks of a box (marks = pixels above 0.5 on the mean-of-4 map of window TAG, pieces of at least 0.25 mm2)."""
import sys, json, os; sys.dont_write_bytecode = True
from lib import *
name, tag = sys.argv[1], sys.argv[2]; c = np.load(f'{T0}/keep/{name}_chart.npz'); y0, y1, x0, x1 = [int(v) for v in c['win']]; w = np.load(f'{T0}/keep/{tag}_chart.npz')['win']
ref = np.load(f'{T0}/maps/{tag}_cons_rv3tta.npz')['array'].astype(np.float32)[y0 - w[0]:y1 - w[0], x0 - w[2]:x1 - w[2]]; lab, n = ndi.label(np.nan_to_num(ref) > 0.5); offs = [-16, -12, -8, -4, 0, 4, 8, 12, 16]
M = {o: np.load(f'{T0}/maps/{name}_rv3_o{o:+03d}_reverse.npz')['array'].astype(np.float32) for o in offs if os.path.exists(f'{T0}/maps/{name}_rv3_o{o:+03d}_reverse.npz')}; out = []
for i, s in enumerate(ndi.find_objects(lab)):
    m = lab[s] == i + 1
    if m.sum() * MM2 < 0.25: continue
    d = dict(box_chart_y0_y1_x0_x1=[s[0].start + y0, s[0].stop + y0, s[1].start + x0, s[1].stop + x0], area_mm2=round(float(m.sum() * MM2), 2), mean_by_offset={o: round(float(np.nanmean(a[s][m])), 2) for o, a in M.items()}, frac_above_half_by_offset={o: round(float(np.nanmean(np.nan_to_num(a[s][m]) > 0.5)), 2) for o, a in M.items()})
    best = max(d['mean_by_offset'], key=d['mean_by_offset'].get); d['offset_of_maximum'] = best; out.append(d)
    print('mark %s %.2f mm2 : mean by offset (-16..+16) %s ; maximum at %+d' % (d['box_chart_y0_y1_x0_x1'], d['area_mm2'], ' '.join('%.2f' % d['mean_by_offset'][o] for o in M), best))
json.dump(out, open(f'/workdir/pommeret/ink0306/prix_out/fable0358_geom/private/depth_sweep_{name}.json', 'w'), indent=1)
