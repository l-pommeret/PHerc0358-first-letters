"""wall_pick.py PEEL.npz ROW K : ids of the peeled surfaces that lie on the traced reference line (row ROW of the chart, height K +- 2.5) -> 'i+j+...'"""
import sys, numpy as np
z = np.load(sys.argv[1]); h = z['heights'].astype(np.float32); s = int(z['stride']); row = int(sys.argv[2]) // s; K = float(sys.argv[3]); ids = []
for i in range(h.shape[0]):
    band = h[i][max(0, row - 3):row + 4]; m = np.isfinite(band) & (np.abs(band - K) <= 2.5)
    if m.any(0).sum() >= 25: ids.append(i + 1)
print('+'.join(map(str, ids)) if ids else '1')
