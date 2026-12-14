"""marks_offset.py : for the marks of the exploration of fable0358_deroule (faces followed with free joints, lamella unknown): where does the pile-followed
horizon of F1 (this study) pass at the same place?  offset = depth of my surface minus depth of the explored face along the slab axis (voxels ; > 0 = my F1 is
deeper, i.e. the explored face is ABOVE F1 on the air side).  CT only."""
import sys, json; sys.dont_write_bytecode = True
from pile import *
d = json.load(open('/workdir/pommeret/ink0306/prix_out/fable0358_deroule/private/marks_exploration_uncertified.json')); marks = d['marks'] if 'marks' in d else [v for v in d.values() if isinstance(v, list)][0]
D = '/workdir/pommeret/ink0306/prix_out/fable0358_deroule/surfaces/states'; out = []
Y0, Y1, X0, X1 = -1500, 5200, -1600, 7000
def sector(y, x):
    big = [1450 - y, y - 2700, x - 4000, 2000 - x]; k = int(np.argmax(big)); return 'TBRL'[k] if max(big) >= 0 else None
cache = {}
for m in marks:
    y0, y1, x0, x1 = m['box_chart_px_y0_y1_x0_x1']; y0 -= y0 % 2; y1 -= y1 % 2; x0 -= x0 % 2; x1 -= x1 % 2; w = sector((y0 + y1) / 2, (x0 + x1) / 2)
    if w is None or not os.path.exists(f'{T0}/keep/A_{w}.npz'): continue
    if w not in cache:
        A = np.load(f'{T0}/keep/A_{w}.npz'); s = np.load(f'{D}/{w}x_explo.npz'); cache[w] = (A['hfin'], A['cls'], A['Pg'], A['N'], int(A['half']), A['win'], s['P'], s['S'])
    hfin, cls, Pg, N, half, win, Pe, Se = cache[w]; sl = (slice((y0 - win[0]) // 2, (y1 - win[0]) // 2), slice((x0 - win[2]) // 2, (x1 - win[2]) // 2))
    pe = Pe[:, y0 - win[0]:y1 - win[0]:2, x0 - win[2]:x1 - win[2]:2]; se = Se[y0 - win[0]:y1 - win[0]:2, x0 - win[2]:x1 - win[2]:2]
    he = half + np.sum((Pg[(slice(None),) + sl] - np.where(se, pe, 0)) * N[(slice(None),) + sl], axis=0); ok = se & (cls[sl] > 0) & np.isfinite(hfin[sl])
    if ok.sum() < 20: out.append(dict(n=m['n'], window=w, box=m['box_chart_px_y0_y1_x0_x1'], note='my surface does not exist here')); continue
    off = (hfin[sl] - he)[ok]; c = cls[sl][ok]
    out.append(dict(n=m['n'], window=w, box=m['box_chart_px_y0_y1_x0_x1'], size_mm=[m['height_mm'], m['width_mm']], ref_mean=m['ref_mean'], offset_median=round(float(np.median(off)), 1), offset_q10=round(float(np.percentile(off, 10)), 1), offset_q90=round(float(np.percentile(off, 90)), 1),
                    frac_same_face=round(float((np.abs(off) < 2).mean()), 2), my_class_locked_air=round(float((c == 2).mean()), 2), my_class_joint=round(float((c == 3).mean()), 2), my_class_carried=round(float((c == 4).mean()), 2)))
for o in out: print(json.dumps(o))
os.makedirs('/workdir/pommeret/ink0306/prix_out/fable0358_geom/private', exist_ok=True); json.dump(out, open('/workdir/pommeret/ink0306/prix_out/fable0358_geom/private/exploration_marks_versus_pile_followed_F1.json', 'w'), indent=1)
