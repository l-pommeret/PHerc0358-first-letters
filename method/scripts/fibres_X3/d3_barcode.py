"""d3_barcode.py NEW_light.npz TAG [D=500] : fibre 'barcode' test across the hinge in a re-flattened chart (CT only).
For each row of the chart, mean of the band-passed CT (planes 13-14, ink pixels excluded) over the D px of W5 right of the hinge, and over the D px of the
flank left of it.  If the horizontal fibres are the same on both limbs and are at the same height, the two profiles correlate at lag 0.
Controls: (a) W5 against W5 across a virtual gap (two adjacent strips of W5) = what a true continuity gives; (b) the flank profile against W5 profiles of
OTHER bands (rows shifted by more than 300 px) = chance level; (c) the same test in the source chart X1 (identity warp)."""
import sys, numpy as np, json
sys.dont_write_bytecode = True
sys.path.insert(0, '/people/pommeret/vesuvius/agents/fable0358_flanc2/scripts')
from fiblib import hp
from scipy import ndimage as ndi
import cv2, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
F = '/workdir/pommeret/ink0306/prix_out/fable0358_flanc/'
tag = sys.argv[2]; D = int(sys.argv[3]) if len(sys.argv) > 3 else 500
st = np.load(F + 'keep/X1_stack.npy', mmap_mode='r'); ct = np.asarray(st[13:15]).astype(np.float32).mean(0); ink = np.nan_to_num(np.load(F + 'maps/X1_cons_rv3tta.npz')['array'].astype(np.float32))
if sys.argv[1] == 'X1':
    lb = np.load(F + 'keep/X1_labels.npz'); src = lb['src']; valid = np.asarray(st[12]) > 0; wc = ct; wi = ink; pad = 0
else:
    g = np.load(sys.argv[1]); sx = np.nan_to_num(g['srcx'], nan=-10); sy = np.nan_to_num(g['srcy'], nan=-10); valid = g['valid']; src = g['src']; pad = int(g['pad'])
    wc = cv2.remap(ct, sx, sy, cv2.INTER_LINEAR); wi = cv2.remap(ink, sx, sy, cv2.INTER_LINEAR)
H, W = valid.shape; noink = ~ndi.binary_dilation(wi > 0.42, iterations=6); SH = float(sys.argv[4]) if len(sys.argv) > 4 else 60.0; GAP = int(sys.argv[5]) if len(sys.argv) > 5 else 150; h = hp(wc, valid, 2.0, SH); ok = ndi.binary_erosion(valid, iterations=5) & noink; h /= h[ok].std()
fl = (src == 2) & valid; w5 = (src == 1) & valid; xx = np.arange(W)[None, :]
xf = np.full(H, -1); xw = np.full(H, -1)
for y in range(H):
    a_ = np.nonzero(fl[y, :2700 + pad])[0]
    if len(a_) < 50: continue
    r = np.nonzero(w5[y, a_[-1]:])[0]
    if len(r): xf[y] = a_[-1]; xw[y] = a_[-1] + r[0]
has = (xw > 0)[:, None]
def prof(m, nmin=120):
    n = m.sum(1); return np.where(n >= nmin, (h * m).sum(1) / np.maximum(n, 1), np.nan)
pF = prof(fl & ok & has & (xx <= xf[:, None] - 20) & (xx > xf[:, None] - 20 - D)); pW = prof(w5 & ok & has & (xx >= xw[:, None] + 20) & (xx < xw[:, None] + 20 + D))
pW2 = prof(w5 & ok & has & (xx >= xw[:, None] + 20 + D + GAP) & (xx < xw[:, None] + 20 + 2 * D + GAP))        # control (a): second W5 strip, 150 px further
def sm(p):                       # remove the slow trend of each profile
    f = np.isfinite(p); q = np.where(f, p, 0); lo = ndi.gaussian_filter1d(q, 3 * SH) / np.maximum(ndi.gaussian_filter1d(f.astype(float), 3 * SH), 1e-3); return np.where(f, p - lo, np.nan)
pF, pW, pW2 = sm(pF), sm(pW), sm(pW2)
def xc(a, b, L):
    bb = np.full_like(b, np.nan)
    if L > 0: bb[L:] = b[:-L]
    elif L < 0: bb[:L] = b[-L:]
    else: bb = b
    m = np.isfinite(a) & np.isfinite(bb); return (np.corrcoef(a[m], bb[m])[0, 1], int(m.sum())) if m.sum() > 150 else (np.nan, 0)
lags = np.arange(-600, 601); res = {}; fig, ax = plt.subplots(4, 1, figsize=(15, 13))
bands = [('rows 2 and 2-3', 1250, 1950), ('row 3 and 3-4', 1950, 2560), ('row 4 (hinge not measured)', 2560, 3150), ('all', 1250, 3150)]
for k, (lab, ya, yb) in enumerate(bands):
    sel = (np.arange(H) >= ya + pad) & (np.arange(H) < yb + pad); a_ = np.where(sel, pW, np.nan); f_ = pF; a2 = np.where(sel, pW2, np.nan)
    c = np.array([xc(a_, f_, L)[0] for L in lags]); n0 = xc(a_, f_, 0)[1]; cc = np.array([xc(a_, a2, L)[0] for L in lags])
    if not np.isfinite(c).any(): print(lab, 'no data'); continue
    j = int(np.nanargmax(c)); far = np.abs(lags) > 60; null = c[far & np.isfinite(c)]; z0 = (c[lags == 0][0] - null.mean()) / null.std(); zmax = (c[j] - null.mean()) / null.std()
    near = np.abs(lags) <= 40; jn = int(np.nanargmax(np.where(near, c, -9))); jc = int(np.nanargmax(cc))
    res[lab] = dict(rows=int(n0), corr_lag0=float(c[lags == 0][0]), z_lag0=float(z0), best_lag_within_40=int(lags[jn]), corr_best_within_40=float(c[jn]), z_best_within_40=float((c[jn] - null.mean()) / null.std()),
                    global_best_lag=int(lags[j]), corr_global_best=float(c[j]), null_mean=float(null.mean()), null_sd=float(null.std()), null_max=float(null.max()), control_W5_W5_best_lag=int(lags[jc]), control_W5_W5_corr=float(cc[jc]))
    print('%-28s rows %4d | flank vs W5: corr at lag 0 %+.3f (z %+.1f) ; best within +-40 px: lag %+3d corr %.3f (z %.1f) ; global best lag %+4d corr %.3f ; chance: mean %.3f sd %.3f max %.3f | control W5-W5: lag %+d corr %.3f' % (
        lab, n0, c[lags == 0][0], z0, lags[jn], c[jn], (c[jn] - null.mean()) / null.std(), lags[j], c[j], null.mean(), null.std(), null.max(), lags[jc], cc[jc]))
    ax[k].plot(lags, c, label='flank vs W5'); ax[k].plot(lags, cc, alpha=.5, label='control: W5 vs W5 (two strips)'); ax[k].axvline(0, color='k', lw=.5); ax[k].set_title('%s (%s)' % (lab, tag)); ax[k].legend(); ax[k].grid(alpha=.3)
plt.tight_layout(); plt.savefig('view/d3_barcode_%s.png' % tag, dpi=70); json.dump(res, open('private/barcode_%s.json' % tag, 'w'), indent=1)
np.savez('keep/barcode_%s.npz' % tag, pF=pF, pW=pW, pW2=pW2, xf=xf, xw=xw, pad=pad)
