"""wall_pick2.py PEEL.npz CHART.npz K : ids of the peeled surfaces lying on the traced lines (rows of the well-traced sections, height K +- 3) -> 'i+j+...'"""
import sys, numpy as np
z = np.load(sys.argv[1]); h = z['heights'].astype(np.float32); s = int(z['stride']); ch = np.load(sys.argv[2]); K = float(sys.argv[3]); vmin = int(ch['vmin']); src = np.unique(ch['src']); found = ch['found']
score = np.zeros(h.shape[0])
for v in src:
    r = (int(v) - vmin) // s
    if r < 0 or r >= h.shape[1]: continue
    f = found[min(found.shape[0] - 1, r * s), ::s][:h.shape[2]]
    for i in range(h.shape[0]):
        row = h[i][r]; score[i] += (np.isfinite(row) & (np.abs(row - K) <= 3.0) & f).sum()
ids = [i + 1 for i in range(h.shape[0]) if score[i] >= 150]
print('+'.join(map(str, ids)) if ids else '1')
