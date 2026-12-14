"""offs_iter.py STATE.npz : offsets to X5b (as offsets.py) broken down by iteration of acquisition and by class (air / joint)."""
from lib import *
from scipy.spatial import cKDTree
s = np.load(sys.argv[1]); P = s['P']; S = s['S']; it = s['it']; cls = s['cls']
r = np.load(f'{T0}/keep/XK_meshchart.npz'); RV = r['valid']; ys, xs = np.nonzero(RV[::2, ::2]); rp = r['P'][:, ::2, ::2][:, ys, xs].T.astype(np.float32); rn = r['N'][:, ::2, ::2][:, ys, xs].T.astype(np.float32); tree = cKDTree(rp)
yq, xq = np.nonzero(S[::2, ::2]); q = P[:, ::2, ::2][:, yq, xq].T.astype(np.float32); d, i = tree.query(q, k=1, distance_upper_bound=40.0, workers=8); ok = np.isfinite(d)
v = q[ok] - rp[i[ok]]; dn = np.sum(v * rn[i[ok]], axis=1); lat = np.sqrt(np.maximum(np.sum(v * v, axis=1) - dn * dn, 0)); f = lat < 3.0
itq = it[::2, ::2][yq, xq][ok][f]; cq = cls[::2, ::2][yq, xq][ok][f]; dn = dn[f]
for k in range(0, int(it.max()) + 1):
    for c, lab in ((1, 'air'), (2, 'joint')) if k > 0 else ((0, 'seed'),):
        m = (itq == k) & (cq == c)
        if m.sum() > 200: print('it %d %-5s facing %6.2f mm2 : median %+6.1f  within2 %4.0f%%  above(6..20) %4.0f%%  below %4.0f%%  farther %4.0f%%' % (k, lab, m.sum() * 4 * MM2, np.median(dn[m]), 100 * (np.abs(dn[m]) < 2).mean(), 100 * ((dn[m] >= 6) & (dn[m] <= 20)).mean(), 100 * ((dn[m] <= -6) & (dn[m] >= -20)).mean(), 100 * (np.abs(dn[m]) > 20).mean()))
