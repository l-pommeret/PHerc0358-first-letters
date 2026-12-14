"""hinge.py OUT.npz c0,c1,step : hinge strip between the lower limb (W2) and the upper limb (limb state RA) of the fold, section by section (planes c = const
of the local frame). In each section the written face is the cheapest path from an anchor on the measured W2 interface to an anchor on the measured limb
face, where a step is cheap when it runs along a papyrus/air boundary with the AIR ON THE RIGHT-HAND SIDE of the direction of travel (floor of the air wedge,
then its wall), moderately expensive inside papyrus (contact to bridge) and expensive in open air or with the wrong polarity. CT only."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from multiprocessing import get_context
KG = '/workdir/pommeret/ink0306/prix_out/fable0358_gauche/keep/'
out = sys.argv[1]; C0, C1, CS = map(int, sys.argv[2].split(',')); STATE = sys.argv[3] if len(sys.argv) > 3 else 'keep/RA10.npz'
fv = np.load('keep/FV.npy', mmap_mode='r'); fr = np.load('keep/FV_frame.npz'); o, tr, tc, n = [fr[k].astype(np.float64) for k in ('o', 'tr', 'tc', 'n')]; FA0, FA1, FB0, FB1, FC0, FC1 = map(int, fr['box'])
st = np.load(STATE); LA = st['A']; LS = st['S']; lc0, lc1, lb0, lb1 = map(int, st['grid'])
g = np.load(KG + 'Wv2_geom.npz'); ys, xs = np.nonzero(g['support']); P = g['Q'][:, ys, xs].T.astype(np.float64); WA = (P - o) @ tr; WB = (P - o) @ n; WC = (P - o) @ tc
m = (WC > C0 - 2) & (WC < C1 + 2) & (WA > -460) & (WA < -200); WA, WB, WC = WA[m], WB[m], WC[m]
A0, A1, B0, B1 = -800, -230, -160, 300; W = A1 - A0; H = B1 - B0
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]          # (da, db)
def section(c):
    im = np.asarray(fv[c - FC0, B0 - FB0:B1 - FB0, A0 - FA0:A1 - FA0]).astype(np.float32); gs = ndi.gaussian_filter(im, 1.0)
    # anchors
    mw = (np.abs(WC - c) < 0.8) & (WA > -345) & (WA < -295)
    if mw.sum() < 3: return c, None
    s1 = (float(np.median(WA[mw])), float(np.median(WB[mw])))
    row = c - lc0; cols = np.nonzero(LS[row])[0]; bb = cols + lb0; aa = LA[row, cols]; ok = (bb >= 90) & (bb <= 280) & (aa > A0 + 5) & (aa < A1 - 5)
    if ok.sum() < 3: return c, None
    j = np.argsort(bb[ok])[:3]; s2 = (float(np.median(aa[ok][j])), float(np.median(bb[ok][j])))
    aa_, bb_ = np.meshgrid(np.arange(A0, A1, dtype=np.float32), np.arange(B0, B1, dtype=np.float32), indexing='xy'); idx = np.arange(H * W).reshape(H, W); rows, cols_, costs = [], [], []
    for da, db in DIRS:
        L = float(np.hypot(da, db)); d = np.array([da, db]) / L; r = np.array([d[1], -d[0]])           # right-hand side of the direction of travel
        ma = aa_ + da / 2; mb = bb_ + db / 2
        air = ndi.map_coordinates(gs, [mb + 1.5 * r[1] - B0, ma + 1.5 * r[0] - A0], order=1, mode='nearest'); pap = ndi.map_coordinates(gs, [mb - 1.5 * r[1] - B0, ma - 1.5 * r[0] - A0], order=1, mode='nearest')
        e_air = np.clip((air - 80) / 40, 0, 1); e_pap = np.clip((120 - pap) / 40, 0, 1); cost = L * (0.03 + 1.0 * e_air + 2.5 * e_pap)
        ya = slice(max(0, -db), H - max(0, db)); xa = slice(max(0, -da), W - max(0, da)); src = idx[ya, xa]; dst = idx[ya.start + db:ya.stop + db, xa.start + da:xa.stop + da]
        rows.append(src.ravel()); cols_.append(dst.ravel()); costs.append(cost[ya, xa].ravel())
    G = coo_matrix((np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols_))), shape=(H * W, H * W)).tocsr()
    i1 = int(round(s1[1] - B0)) * W + int(round(s1[0] - A0)); i2 = int(round(s2[1] - B0)) * W + int(round(s2[0] - A0))
    dist, pred = dijkstra(G, directed=True, indices=i1, return_predecessors=True)
    if not np.isfinite(dist[i2]): return c, None
    path = [i2]
    while path[-1] != i1 and len(path) < 5000: path.append(int(pred[path[-1]]))
    path = np.array(path[::-1]); pb, pa = np.divmod(path, W); line = np.stack([pa + A0, pb + B0], 1).astype(np.float32)
    # quality per step: is there air on the right-hand side ?
    dl = np.gradient(line, axis=0); dl /= np.maximum(np.linalg.norm(dl, axis=1, keepdims=True), 1e-6); rr = np.stack([dl[:, 1], -dl[:, 0]], 1)
    air = ndi.map_coordinates(gs, [line[:, 1] + 1.5 * rr[:, 1] - B0, line[:, 0] + 1.5 * rr[:, 0] - A0], order=1, mode='nearest'); exposed = air < 95
    return c, (line, exposed, float(dist[i2]), s1, s2)
if __name__ == '__main__':
    cs = list(range(C0, C1, CS)); res = {}
    with get_context('fork').Pool(8) as pool:
        for c, r in pool.imap_unordered(section, cs):
            if r is not None: res[c] = r
    print('sections', len(cs), 'traced', len(res))
    ks = sorted(res); np.savez_compressed(out, cs=np.array(ks), **{'L%+05d' % c: res[c][0] for c in ks}, **{'E%+05d' % c: res[c][1] for c in ks}, cost=np.array([res[c][2] for c in ks]), s1=np.array([res[c][3] for c in ks]), s2=np.array([res[c][4] for c in ks]))
    for c in ks[::max(1, len(ks) // 12)]: print('c', c, 'len', len(res[c][0]), 'exposed frac %.2f' % res[c][1].mean(), 'cost %.0f' % res[c][2], 's1', np.round(res[c][3], 0), 's2', np.round(res[c][4], 0))
