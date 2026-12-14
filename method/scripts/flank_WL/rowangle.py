"""rowangle.py CHART.npz [MAPNAME] : row angle (deg; >0 = rows descend to the right) of a reference ink map transported by 3D correspondence into CHART."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartlib import Chart
ref = sys.argv[2] if len(sys.argv) > 2 else 'Wv2'
m = np.nan_to_num(np.load('maps/%s_rv3_o+00_reverse.npz' % ref)['array'].astype(np.float32)); Qf = np.load('keep/%s_geom.npz' % ref)['Q']
ys, xs = np.nonzero(m[::3, ::3] > 0.5); ys *= 3; xs *= 3; pts = Qf[:, ys, xs].T[:, ::-1]
g = np.load(sys.argv[1]); key = 'Q' if 'Q' in g.files else 'P'; C = Chart(g[key], g['valid'], st=3); y, x, d = C.locate(pts); ok = d < 6; y = y[ok].astype(float); x = x[ok].astype(float)
best = []
for th in np.arange(-15, 15.01, 0.25):
    t = np.radians(th); yr = y * np.cos(t) - x * np.sin(t); h, _ = np.histogram(yr, bins=np.arange(yr.min(), yr.max() + 25, 25)); best.append((float(np.var(h)), th))
best.sort(reverse=True); print('mapped', int(ok.sum()), 'row angle candidates', [b[1] for b in best[:5]]); print('ANGLE', best[0][1])
