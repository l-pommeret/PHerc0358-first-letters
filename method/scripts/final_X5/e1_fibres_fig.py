"""e1_fibres_fig.py OUT.png : direction of the horizontal papyrus fibres on the mesh X1 (before) and X3 (after), block by block, by the projection estimator
(f1b_fibproj.py: follows a known rotation to +-0.2 deg), and its distribution on each limb of the fold. CT only, ink pixels excluded. Writes private/XG_fibres_before_after.json."""
import sys, json, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
F = '/workdir/pommeret/ink0306/prix_out/fable0358_flanc/'; out = sys.argv[1]
a = np.load('keep/XF_fibP.npz'); b = np.load('keep/XG_fibP.npz'); sa = np.load(F + 'keep/XF_masks.npz')['src']; sb = np.load('keep/X3_labels.npz')['src']
fig, ax = plt.subplots(1, 3, figsize=(27, 7.2), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1])); res = {}
for k, (d, s, ttl, off) in enumerate([(a, sa, 'X1 (fable0358_flanc): isometric flattening only', 0), (b, sb, 'X3 (this study): flattening with the continuity of the fibres', 160)]):
    A = np.where(d['weight'] > 0.15, d['angle'], np.nan); ys, xs = d['ys'], d['xs']; im = ax[k].imshow(A, cmap='RdBu_r', vmin=-12, vmax=12, extent=(xs[0] - 40, xs[-1] + 40, ys[-1] + 40, ys[0] - 40))
    ax[k].set_title('%s\ndirection of the horizontal fibres per 3 mm block (degrees; 0 = along the rows; negative = rising to the right)' % ttl, fontsize=10)
    ax[k].contour(np.arange(0, s.shape[1], 8), np.arange(0, s.shape[0], 8), (s[::8, ::8] == 2).astype(float), [0.5], colors='g', linewidths=1.2); plt.colorbar(im, ax=ax[k], shrink=.75)
    ax[k].set_xlim(350 + off, 4350 + off); ax[k].set_ylim(3300 + off, 1000 + off); ax[k].set_xlabel('chart x (px = voxels); green: limit of the upper limb (flank)')
    S = s[np.ix_(np.clip(ys, 0, s.shape[0] - 1), np.clip(xs, 0, s.shape[1] - 1))]; yin = (ys[:, None] > 1200 + off) & (ys[:, None] < 3200 + off)
    for lab, sel, c in (('upper limb (flank), within 12 mm of the hinge', (S == 2) & (xs[None, :] > 1000 + off) & yin, '#c85f00'), ('lower limb (W5), within 9 mm of the hinge', (S == 1) & (xs[None, :] < 2700 + off) & yin, '#2a6fb0'),
                        ('lower limb (W5), further right (held)', (S == 1) & (xs[None, :] >= 2700 + off) & yin, '#888888')):
        v = A[sel & np.isfinite(A)]
        if not v.size: continue
        ax[2].hist(v, bins=np.arange(-16, 16.01, 1), histtype='step', lw=2.4 if k else 1.3, ls='-' if k else '--', color=c, density=True, label='%s, %s: median %+.1f, IQR %+.1f..%+.1f' % ('X3' if k else 'X1', lab, np.median(v), *np.percentile(v, [25, 75])))
        res['%s | %s' % ('X3' if k else 'X1', lab)] = dict(blocks=int(v.size), median=round(float(np.median(v)), 2), q25=round(float(np.percentile(v, 25)), 2), q75=round(float(np.percentile(v, 75)), 2), p5=round(float(np.percentile(v, 5)), 2), p95=round(float(np.percentile(v, 95)), 2), rms=round(float(np.sqrt((v ** 2).mean())), 2), share_within_2deg=round(float((np.abs(v) <= 2).mean()), 3))
ax[2].set_title('distribution of the block directions (dashed: X1, solid: X3)', fontsize=10); ax[2].legend(fontsize=7.5, loc='upper left'); ax[2].grid(alpha=.3); ax[2].axvline(0, color='k', lw=.6); ax[2].set_xlabel('degrees'); ax[2].set_ylim(0, ax[2].get_ylim()[1] * 1.45)
plt.tight_layout(); plt.savefig(out, dpi=110); json.dump(res, open('private/XG_fibres_before_after.json', 'w'), indent=1)
for k_, v_ in res.items(): print(k_, v_)
