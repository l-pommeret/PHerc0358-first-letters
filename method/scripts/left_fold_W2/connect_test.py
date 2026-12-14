"""connect_test.py NAME : erosion robustness of the support connecting marks to the A of row 3 (support = measured interface, closed by 3 px to remove the hairline gaps of the snapping step)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from chartlib import Chart, MARKS, luc_strokes
n = sys.argv[1]; g = np.load('keep/%s_geom.npz' % n); S = ndi.binary_closing(g['support'], iterations=3); C = Chart(g['Q'], g['valid'])
m = np.nan_to_num(np.load('maps/%s_rv3_o+00_reverse.npz' % n)['array'].astype(np.float32))
pts = {k: np.array(v, float) for k, v in MARKS.items() if k != 'NM_r4'}
for nm, p in luc_strokes():
    if 'gamma' in nm: pts['luc ' + nm[11:40]] = p.mean(0)
loc = {k: C.locate(v)[:2] for k, v in pts.items()}
# extra targets: ink components (>0.5) left of the bar
lab, nl = ndi.label(m > 0.5); 
for r in (0, 4, 8, 12, 16, 24):
    E = ndi.binary_erosion(S, iterations=r) if r else S; L, _ = ndi.label(E, structure=np.ones((3, 3)))
    def lab_at(y, x):
        w = L[max(y - 40, 0):y + 41, max(x - 40, 0):x + 41]; v = w[w > 0]; return np.bincount(v).argmax() if len(v) else 0
    la = lab_at(*loc['A_r3']); out = []
    for k, (y, x) in loc.items(): out.append('%s:%s' % (k, 'Y' if (la and lab_at(y, x) == la) else 'n'))
    print('erosion %2d px (%3d um, corridors >= %3d um): %s' % (r, r * 9.362, 2 * r * 9.362, ' '.join(out)))
