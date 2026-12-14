import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
tag = sys.argv[1]; out = sys.argv[2]; mk = sys.argv[3]
d = np.load('keep/d1_angles_%s.npz' % tag); ys, xs = d['ys'], d['xs']; src = np.load(mk)['src']
fig, ax = plt.subplots(2, 2, figsize=(22, 13))
for a, (k, cen, ttl) in zip(ax.ravel(), [('p13-14H', 0, 'H family, planes 13-14'), ('p17-19H', 0, 'H family, planes 17-19'), ('p15-16V', 90, 'V family (angle - 90), planes 15-16'), ('p17-19V', 90, 'V family (angle - 90), planes 17-19')]):
    A = d[k + '_A'] - cen; im = a.imshow(A, cmap='RdBu_r', vmin=-12, vmax=12, extent=(xs[0] - 40, xs[-1] + 40, ys[-1] + 40, ys[0] - 40)); a.set_title(ttl); plt.colorbar(im, ax=a, shrink=0.7)
    a.contour(np.arange(0, src.shape[1], 8), np.arange(0, src.shape[0], 8), (src[::8, ::8] == 2).astype(float), [0.5], colors='g', linewidths=1)
    for i in range(0, len(ys), 2):
        for j in range(0, len(xs), 2):
            if np.isfinite(A[i, j]): a.text(xs[j], ys[i], '%.0f' % A[i, j], fontsize=5, ha='center', va='center')
    a.set_xlim(xs[0] - 40, xs[-1] + 40); a.set_ylim(ys[-1] + 40, ys[0] - 40)
plt.tight_layout(); plt.savefig(out, dpi=70)
