"""a2_distview.py NEW_geom.npz OUT.png : stretch map of a chart against its 3-D positions (8-px cells): max(|lx-1|, |ly-1|), shear ; outline of the X1 signs carried to the chart."""
import sys, numpy as np, cv2, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.dont_write_bytecode = True
sys.path.insert(0, '/people/pommeret/vesuvius/agents/fable0358_flanc2/scripts')
from metriclib import cells
F = '/workdir/pommeret/ink0306/prix_out/fable0358_flanc/'
g = np.load(sys.argv[1]); Q = g['Q']; valid = g['valid']; c = cells(Q, valid, 8, 2.0); mk = np.load(F + 'keep/X1_masks.npz')
if 'srcx' in g.files:
    sx = np.nan_to_num(g['srcx'], nan=-10); sy = np.nan_to_num(g['srcy'], nan=-10); ink = sum(cv2.remap(mk['hard%d' % n].astype(np.uint8), sx, sy, cv2.INTER_NEAREST) for n in range(1, 14)) > 0; src = g['src']
else: ink = sum(mk['hard%d' % n] for n in range(1, 14)) > 0; src = np.load(F + 'keep/X1_labels.npz')['src']
d = np.where(c['valid'], np.maximum(np.abs(c['lx'] - 1), np.abs(c['ly'] - 1)), np.nan); sh = np.where(c['valid'], c['shear'], np.nan); ar = np.where(c['valid'], c['area'], np.nan)
fig, ax = plt.subplots(1, 3, figsize=(30, 8))
for a, (M, t, vm, cm) in zip(ax, [(d, 'max(|lx-1|, |ly-1|)', 0.2, 'magma'), (sh, 'shear (deg)', 12, 'magma'), (ar - 1, 'area factor - 1', 0.2, 'RdBu_r')]):
    im = a.imshow(M, cmap=cm, vmin=(-vm if cm == 'RdBu_r' else 0), vmax=vm, extent=(0, valid.shape[1], valid.shape[0], 0)); plt.colorbar(im, ax=a, shrink=.7); a.set_title(t)
    a.contour(ink[::4, ::4], [0.5], colors='c', linewidths=.6, extent=(0, valid.shape[1], 0, valid.shape[0]), origin='upper'); a.contour((src == 2)[::8, ::8].astype(float), [0.5], colors='g', linewidths=.6, extent=(0, valid.shape[1], 0, valid.shape[0]), origin='upper')
    a.set_xlim(900, 3200); a.set_ylim(3400, 1200)
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=60)
