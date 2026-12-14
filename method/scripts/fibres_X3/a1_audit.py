"""a1_audit.py NEW_geom.npz [SIGNDEF_X1.json] : metric audit of the re-flattened chart against the 3-D positions (8-px cells), per source patch and inside the
X1 examination area carried to the new chart ; position of the X1 signs (boxes of the X1 ink map carried to the new chart: a posteriori check, the ink map
is NOT used by the flattening)."""
import sys, json, numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, '/people/pommeret/vesuvius/agents/fable0358_flanc2/scripts')
from metriclib import cells, summary, cellmask
from scipy import ndimage as ndi
F = '/workdir/pommeret/ink0306/prix_out/fable0358_flanc/'
g = np.load(sys.argv[1]); Q = g['Q']; valid = g['valid']; src = g['src']; sx = np.nan_to_num(g['srcx'], nan=-10); sy = np.nan_to_num(g['srcy'], nan=-10); pad = int(g['pad'])
mk = np.load(F + 'keep/X1_masks.npz'); zone = cv2.remap(mk['zone'].astype(np.uint8), sx, sy, cv2.INTER_NEAREST) > 0
c8 = cells(Q, valid, 8, 2.0); pr = lambda lab, m: print('%-28s' % lab, {k: summary(c8, cellmask(m, 8)).get(k) for k in ('cells', 'frac_outside_20pct', 'frac_outside_10pct', 'frac_outside_5pct', 'shear_deg_q50_90_99')})
pr('whole', valid); pr('W5', valid & (src == 1)); pr('flank', valid & (src == 2)); pr('X1 zone', valid & zone); pr('X1 zone, W5', valid & zone & (src == 1)); pr('X1 zone, flank', valid & zone & (src == 2))
ink = np.nan_to_num(np.load(F + 'maps/X1_cons_rv3tta.npz')['array'].astype(np.float32)); wi = cv2.remap(ink, sx, sy, cv2.INTER_LINEAR); wi[~valid] = 0
res = {}
for n in range(1, 14):
    m0 = mk['hard%d' % n]; ys, xs = np.nonzero(m0); m = cv2.remap(m0.astype(np.uint8), sx, sy, cv2.INTER_NEAREST) > 0; y2, x2 = np.nonzero(m)
    if not len(y2): print(n, 'lost'); continue
    res[n] = dict(old=[int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())], new=[int(y2.min()) - pad, int(y2.max()) - pad, int(x2.min()) - pad, int(x2.max()) - pad], area_ratio=float(m.sum() / m0.sum()))
    print('sign %2d: X1 box y %d-%d x %d-%d -> new y %d-%d x %d-%d (dy top %+d bottom %+d ; dx left %+d right %+d) ; area ratio %.3f' % ((n,) + tuple(res[n]['old']) + tuple(res[n]['new']) + (res[n]['new'][0] - res[n]['old'][0], res[n]['new'][1] - res[n]['old'][1], res[n]['new'][2] - res[n]['old'][2], res[n]['new'][3] - res[n]['old'][3], res[n]['area_ratio'])))
MM = 9.362e-3
r3 = [res[k]['new'] for k in (7, 8, 9)]; r4 = [res[k]['new'] for k in (11, 12)]; o3 = [res[k]['old'] for k in (7, 8, 9)]; o4 = [res[k]['old'] for k in (11, 12)]
for lab, s, R, O in (('sign 6 vs signs 7-9', 6, r3, o3), ('sign 10 vs signs 11-12', 10, r4, o4)):
    print('%s: top %+.2f mm bottom %+.2f mm (X1: top %+.2f bottom %+.2f) ; + = lower than the row' % (lab, (res[s]['new'][0] - np.median([r[0] for r in R])) * MM, (res[s]['new'][1] - np.median([r[1] for r in R])) * MM,
          (res[s]['old'][0] - np.median([r[0] for r in O])) * MM, (res[s]['old'][1] - np.median([r[1] for r in O])) * MM))
if len(sys.argv) > 2: json.dump(res, open(sys.argv[2], 'w'), indent=1)
