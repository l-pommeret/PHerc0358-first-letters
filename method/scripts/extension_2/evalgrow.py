"""evalgrow.py STATE.npz : compare a re-grown state with X5b (known ground): signed distance along the X5b normal at the same chart pixel."""
import sys; sys.dont_write_bytecode = True
from pile import *
s = np.load(sys.argv[1]); P = s['P']; S = s['S']; it = s['it']; cls = s['cls']; y0, y1, x0, x1 = s['win']
g = np.load(f'{T0}/keep/XK_meshchart.npz'); ya, yb = max(y0, 0), min(y1, g['valid'].shape[0]); xa, xb = max(x0, 0), min(x1, g['valid'].shape[1])
sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0)); P0 = g['P'][:, ya:yb, xa:xb]; N0 = g['N'][:, ya:yb, xa:xb].astype(np.float32); V0 = g['valid'][ya:yb, xa:xb]
from scipy.spatial import cKDTree
ys, xs = np.nonzero(V0[::2, ::2]); pts = P0[:, ::2, ::2][:, ys, xs].T; nrm = N0[:, ::2, ::2][:, ys, xs].T; tree = cKDTree(pts)
ev = S & (it > 0); ev[::3] = False; ev[:, ::3] = False     # subsample for speed
yy, xx = np.nonzero(ev); q = P[:, yy, xx].T; dd, ii = tree.query(q, workers=8); v = q - pts[ii]; dn = np.sum(v * nrm[ii], axis=1); lat = np.sqrt(np.maximum(dd ** 2 - dn ** 2, 0))
face = lat < 3; d = np.full(S.shape, np.nan, np.float32); d[yy[face], xx[face]] = -dn[face]; ev = np.isfinite(d); sl = (slice(None), slice(None)); k9 = 9.0   # positive = deeper than X5b
st = lambda m: '%.1f mm2 : <2 %.1f%% ; 2-5 %.1f%% ; >5 above %.1f%% below %.1f%% ; median %+.2f' % (m.sum() * MM2 * k9 / 4, 100 * (np.abs(d[m]) < 2).mean(), 100 * ((np.abs(d[m]) >= 2) & (np.abs(d[m]) <= 5)).mean(), 100 * (d[m] < -5).mean(), 100 * (d[m] > 5).mean(), np.median(d[m])) if m.sum() else 'none'
print('ALL (facing X5b within 3 voxels laterally)', st(ev)); print(' locked air', st(ev & (cls[sl] == 2))); print(' locked joint', st(ev & (cls[sl] == 3))); print(' carried', st(ev & (cls[sl] == 4)))
for k in range(1, int(it.max()) + 1): print('  it %d' % k, st(ev & (it[sl] == k)), '| locked', st(ev & (it[sl] == k) & (cls[sl] == 2)))
