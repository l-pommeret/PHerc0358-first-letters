"""check_signs.py CONS_MAP.npz SIGNDEF.json SIGNS_ZONE.json : recomputes, from the reproduced Reader V3 consensus, the extent of every
sign (connected marks above 0.5 of at least 400 px lying inside the sign's search box, same rule as method/scripts/final_X5/x_zone.py)
and compares it with the box `box05` stored in SIGNS_ZONE.json, which make_exam_image.py uses for the brackets and dimensions.
The search boxes of SIGNDEF.json (one per sign, in chart pixels) only say where to look and how to number; the extents come from the map."""
import sys, json, numpy as np
from scipy import ndimage as ndi
sys.dont_write_bytecode = True
cons = np.nan_to_num(np.load(sys.argv[1])['array'].astype(np.float32), nan=0.0)
sdef = json.load(open(sys.argv[2])); sz = {s['n']: s for s in json.load(open(sys.argv[3]))['signs']}
lab, n = ndi.label(cons > 0.5); sl = ndi.find_objects(lab); bad = 0
for s in sdef:
    y0, y1, x0, x1 = s['box']
    ids = [i + 1 for i, b in enumerate(sl) if b[0].start >= y0 and b[0].stop <= y1 and b[1].start >= x0 and b[1].stop <= x1 and (lab[b] == i + 1).sum() >= 400]
    hard = np.isin(lab, ids)
    if not hard.any(): print('sign %2d: NO MARK above 0.5 in its search box' % s['n']); bad += 1; continue
    ys, xs = np.nonzero(hard); hb = [int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1]
    ref = sz.get(s['n'], {}).get('box05'); ok = ref == hb; bad += not ok
    print('sign %2d (row %d): extent %s  submitted %s  %s' % (s['n'], s['row'], hb, ref, 'same' if ok else 'DIFFERENT'))
print('SIGNS_CHECK', 'all sign extents identical to the submitted ones' if not bad else '%d sign(s) differ' % bad)
