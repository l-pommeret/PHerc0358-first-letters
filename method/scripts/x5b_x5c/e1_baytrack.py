"""e1_baytrack.py : the face of the signs followed INTO the bay left of sign 6 (extended chart keep/E_chart.npz, slab keep/E_thick.npy, passages keep/E100_faces.npz).
Seeds: every 10th pixel of the 40-px collar of X5 around the bay where the 12 seeds of the whole chart agree (spread < 1) : the followed face there, at its depth.
Same rule as everywhere (tolerance 0.7 voxel per pixel, flat paths first).  -> keep/E_track.npz (h relative to the extended chart, gap, thickness)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tracklib
g = np.load('keep/E_chart.npz'); Y0, Y1, X0, X1 = g['win']; fill = g['fill']; rend = g['valid']; v5 = g['x5valid']
F = np.load('keep/E100_faces.npz'); up = F['up'].astype(np.float32); dn = F['dn'].astype(np.float32)
D = np.load('keep/DEV_100.npz'); hc = D['hc'][Y0:Y1, X0:X1].astype(np.float32); sp = D['spread'][Y0:Y1, X0:X1].astype(np.float32)
col = rend & v5 & np.isfinite(hc) & (sp < 1.0); ys, xs = np.nonzero(col); seeds = [(int(y), int(x), float(hc[y, x])) for y, x in zip(ys[::10], xs[::10])]; print('seeds in the collar', len(seeds))
res = {}
for tol in (0.7, 0.5):
    h, cost = tracklib.track(up, seeds, tol, allow=rend); gap, th = tracklib.gap_thick(h, up, dn); ok = np.isfinite(h) & fill
    print('tol %.1f : bay reached %.2f mm2 of %.2f (%.0f %%) ; depth relative to the membrane q10/50/90 %s ; air above q25/50/75 %s ; exposed (>= 4 voxels of air) %.0f %% ; thickness q50 %.1f' % (
        tol, ok.sum() * 9.362e-3 ** 2, fill.sum() * 9.362e-3 ** 2, 100 * ok.sum() / fill.sum(), np.percentile(h[ok], [10, 50, 90]).round(1), np.percentile(gap[ok], [25, 50, 75]).round(1), 100 * (gap[ok] >= 4).mean(), np.median(th[ok])))
    res['h%02d' % int(tol * 10)] = h; res['gap%02d' % int(tol * 10)] = gap; res['th%02d' % int(tol * 10)] = th
a, b = res['h07'], res['h05']; m = np.isfinite(a) & np.isfinite(b) & fill; print('two tolerances agree within 1.5 voxels on %.2f of their common bay pixels' % (np.abs(a - b)[m] < 1.5).mean())
c = np.isfinite(a) & col; print('collar: followed again = whole-chart consensus within 1.5 voxels on %.3f' % (np.abs(a - hc)[c] < 1.5).mean())
np.savez_compressed('keep/E_track.npz', win=g['win'], **res)
