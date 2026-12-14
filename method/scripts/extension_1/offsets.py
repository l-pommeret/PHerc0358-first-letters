"""offsets.py STATE.npz [REF_chart.npz | REF_state.npz] [--new] [--box y0,y1,x0,x1] : signed offset (along the reference normal, + = air side) of the surface of
STATE to a reference surface, for the points that face a reference point (lateral distance < 3 voxels).  Default reference: the chart of X5b.
Used for (1) the ordered return test (a state grown back from a far patch must arrive ON the reference, the lamellae above / below must not),
(2) the agreement of two independent windows where they overlap."""
from lib import *
import argparse, json
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument('state'); ap.add_argument('ref', nargs='?', default=f'{T0}/keep/XK_meshchart.npz'); ap.add_argument('--new', action='store_true'); ap.add_argument('--box', default='')
ap.add_argument('--refnew', action='store_true'); ap.add_argument('--refbox', default=''); ap.add_argument('--it0', type=int, default=1); ap.add_argument('--json', default=''); ap.add_argument('--mask', default=''); a = ap.parse_args()
s = np.load(a.state); P = s['P']; S = s['S'].copy()
if a.new: S &= s['it'] >= a.it0
if a.mask: S &= np.load(a.mask)['linked']
if a.box:
    y0, y1, x0, x1 = map(int, a.box.split(',')); w = s['win']; m = np.zeros_like(S); m[max(0, y0 - w[0]):max(0, y1 - w[0]), max(0, x0 - w[2]):max(0, x1 - w[2])] = True; S &= m
r = np.load(a.ref)
if 'valid' in r.files: RP = r['P']; RV = r['valid'].copy(); RN = r['N'].astype(np.float32)
else:
    RP = r['P']; RV = r['S'].copy(); sg = float(r['sgn'])
    if a.refnew: RV &= r['it'] > 0
    if a.refbox:
        y0, y1, x0, x1 = map(int, a.refbox.split(',')); w = r['win']; m = np.zeros_like(RV); m[max(0, y0 - w[0]):max(0, y1 - w[0]), max(0, x0 - w[2]):max(0, x1 - w[2])] = True; RV &= m
    Pz = np.where(RV, RP, 0); wv = ndi.gaussian_filter(RV.astype(np.float32), 2.0); Q = np.stack([ndi.gaussian_filter(Pz[c], 2.0) / np.maximum(wv, 1e-6) for c in range(3)])
    dy = np.stack([np.gradient(Q[c], axis=0) for c in range(3)]); dx = np.stack([np.gradient(Q[c], axis=1) for c in range(3)]); RN = np.cross(dy, dx, axis=0); RN /= np.linalg.norm(RN, axis=0, keepdims=True) + 1e-9; RN *= sg
    RV &= ndi.binary_erosion(RV, iterations=3)
ys, xs = np.nonzero(RV[::2, ::2]); rp = RP[:, ::2, ::2][:, ys, xs].T.astype(np.float32); rn = RN[:, ::2, ::2][:, ys, xs].T.astype(np.float32)
tree = cKDTree(rp); yq, xq = np.nonzero(S[::2, ::2]); q = P[:, ::2, ::2][:, yq, xq].T.astype(np.float32)
if len(q) == 0: print('no points'); sys.exit()
d, i = tree.query(q, k=1, distance_upper_bound=40.0, workers=8); ok = np.isfinite(d); v = q[ok] - rp[i[ok]]; dn = np.sum(v * rn[i[ok]], axis=1); lat = np.sqrt(np.maximum(np.sum(v * v, axis=1) - dn * dn, 0)); f = lat < 3.0; dn = dn[f]
res = dict(points=int(len(q)), facing=int(f.sum()), facing_mm2=float(f.sum() * 4 * MM2))
if f.sum():
    res.update(median=float(np.median(dn)), q25=float(np.percentile(dn, 25)), q75=float(np.percentile(dn, 75)), within2=float((np.abs(dn) < 2).mean()), above_6_20=float(((dn >= 6) & (dn <= 20)).mean()), below_6_20=float(((dn <= -6) & (dn >= -20)).mean()), farther=float((np.abs(dn) > 20).mean()))
print(json.dumps(res))
if a.json: json.dump(res, open(a.json, 'w'), indent=1)
