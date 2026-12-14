import sys, numpy as np
sys.dont_write_bytecode = True
K = '/workdir/pommeret/ink0306/prix_out/fable0358_2/keep/'
peel = np.load(K + 'BL_peel.npz'); hs = peel['heights']; g = np.load(K + 'L1_geom.npz'); h1 = g['hs'][::2, ::2]; dist = g['dist'][::2, ::2]
U1, D1, U2, D2 = [], [], [], []
for i in range(1, len(hs)):
    h = hs[i].astype(np.float32); f = np.isfinite(h); n = int(f.sum())
    if n < 8000: continue
    d = (h - h1[:h.shape[0], :h.shape[1]])[f]; dd = dist[:h.shape[0], :h.shape[1]][f]; near = dd < 100
    if near.sum() < 0.5 * n: continue
    med = float(np.median(d[near])); spread = float(np.percentile(d[near], 90) - np.percentile(d[near], 10))
    if spread > 14: continue
    if -18 <= med <= -8: U1.append((i + 1, n, round(med, 1)))
    elif 8 <= med <= 18: D1.append((i + 1, n, round(med, 1)))
    elif -34 <= med <= -20: U2.append((i + 1, n, round(med, 1)))
    elif 20 <= med <= 34: D2.append((i + 1, n, round(med, 1)))
for nm, L in [('U1', U1), ('D1', D1), ('U2', U2), ('D2', D2)]:
    L.sort(key=lambda r: -r[1]); print(nm, 'area mm2', round(sum(r[1] for r in L) * 4 * 9.362e-3 ** 2, 1), '+'.join(str(r[0]) for r in L[:14]), L[:6])
