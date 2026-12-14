"""bt_eval.py NAME : arrival of an ordered-return state on X5b. For every iteration, the points that face X5b (lateral < 3 voxels): signed offset along the normal of X5b.
Arrival = the first iterations (at most 3) that bring at least 0.3 mm2 facing X5b in all. Verdict PASS (>= 70 % within 2 voxels and |median| < 2), FAIL (|median| >= 5 or < 30 % within 2), UNCLEAR, NOARRIVAL."""
from lib import *
import json
from scipy.spatial import cKDTree
name = sys.argv[1]; s = np.load(f'{T0}/states/{name}_last.npz'); P = s['P']; S = s['S'] & (s['it'] > 0); it = s['it']
r = np.load(f'{T0}/keep/XK_meshchart.npz'); RV = r['valid']; ys, xs = np.nonzero(RV[::2, ::2]); rp = r['P'][:, ::2, ::2][:, ys, xs].T.astype(np.float32); rn = r['N'][:, ::2, ::2][:, ys, xs].T.astype(np.float32); tree = cKDTree(rp)
yq, xq = np.nonzero(S[::2, ::2]); res = dict(name=name, new_mm2=float(S.sum() * MM2))
if len(yq):
    q = P[:, ::2, ::2][:, yq, xq].T.astype(np.float32); d, i = tree.query(q, k=1, distance_upper_bound=40.0, workers=4); ok = np.isfinite(d)
    v = q[ok] - rp[i[ok]]; dn = np.sum(v * rn[i[ok]], axis=1); lat = np.sqrt(np.maximum(np.sum(v * v, axis=1) - dn * dn, 0)); f = lat < 3.0; itq = it[::2, ::2][yq, xq][ok][f]; dn = dn[f]
    its = [k for k in range(1, int(it.max()) + 1) if (itq == k).sum() * 4 * MM2 >= 0.05]; sel = np.zeros(len(dn), bool); used = []
    for k in its:
        sel |= itq == k; used.append(k)
        if sel.sum() * 4 * MM2 >= 0.3 and len(used) >= 2 or len(used) >= 3: break
    if sel.sum() * 4 * MM2 >= 0.3:
        a = dn[sel]; res.update(arrival_iterations=used, facing_mm2=float(sel.sum() * 4 * MM2), median=float(np.median(a)), within2=float((np.abs(a) < 2).mean()), above_6_20=float(((a >= 6) & (a <= 20)).mean()), below_6_20=float(((a <= -6) & (a >= -20)).mean()), farther=float((np.abs(a) > 20).mean()))
        res['verdict'] = 'PASS' if (res['within2'] >= 0.7 and abs(res['median']) < 2) else ('FAIL' if (abs(res['median']) >= 5 or res['within2'] < 0.3) else 'UNCLEAR')
    else: res['verdict'] = 'NOARRIVAL'
else: res['verdict'] = 'NOARRIVAL'
print(json.dumps(res))
