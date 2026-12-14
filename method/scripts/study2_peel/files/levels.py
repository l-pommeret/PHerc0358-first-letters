import sys, numpy as np
sys.dont_write_bytecode = True
peel = np.load('/dev/shm/pommeret_fable0358_2/H_peel.npz'); hs = peel['heights']; areas = peel['areas']
lev = {'HU2': (10, 27), 'HU1': (28, 41), 'HF': (43, 53), 'HD1': (55, 67), 'HD2': (69, 86)}
out = {}
for i in range(len(hs)):
    h = hs[i].astype(np.float32); f = np.isfinite(h); n = int(f.sum())
    if n < 6000: continue
    med = float(np.nanmedian(h)); spread = float(np.nanpercentile(h, 90) - np.nanpercentile(h, 10))
    for nm, (a, b) in lev.items():
        if a <= med <= b and spread < 12: out.setdefault(nm, []).append((i + 1, n, round(med, 1)))
for nm, L in out.items():
    L.sort(key=lambda r: -r[1]); print(nm, 'area_mm2', round(sum(r[1] for r in L) * 4 * 9.362e-3 ** 2, 1), 'IDS', '+'.join(str(r[0]) for r in L[:20]), L[:5])
