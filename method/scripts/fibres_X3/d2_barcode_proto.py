"""d2_barcode_proto.py : prototype. Transverse profile ('barcode') of the horizontal fibres on each side of the hinge of X1, per band of the chart."""
import sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/people/pommeret/vesuvius/agents/fable0358_flanc2/scripts')
from fiblib import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
F = '/workdir/pommeret/ink0306/prix_out/fable0358_flanc/'
st = np.load(F + 'keep/XF_stack.npy', mmap_mode='r'); mk = np.load(F + 'keep/XF_masks.npz'); src = mk['src']
PL = tuple(map(int, sys.argv[1].split('-'))) if len(sys.argv) > 1 else (13, 14); D = int(sys.argv[2]) if len(sys.argv) > 2 else 400
Y0, Y1, X0, X1 = 1100, 3300, 600, 3200
img = np.asarray(st[PL[0]:PL[1] + 1, Y0:Y1, X0:X1]).astype(np.float32).mean(0); valid = np.asarray(st[12, Y0:Y1, X0:X1]) > 0; s = src[Y0:Y1, X0:X1]
ink = np.nan_to_num(np.load(F + 'maps/XF_cons_rv3tta.npz')['array'].astype(np.float32))[Y0:Y1, X0:X1]; noink = ~ndi.binary_dilation(ink > 0.42, iterations=6)
h = hp(img, valid, 1.5, 14.0); h /= h[valid].std(); ok = ndi.binary_erosion(valid, iterations=5) & noink
H, W = valid.shape; yy, xx = np.mgrid[0:H, 0:W]
# hinge: per row, the right-most flank pixel and the left-most W5 pixel to its right
fl = (s == 2); w5 = (s == 1)
xf = np.where(fl.any(1), W - 1 - np.argmax(fl[:, ::-1], 1), -1)
xw = np.full(H, -1)
for y in range(H):
    if xf[y] < 0: continue
    r = np.nonzero(w5[y, xf[y]:])[0]
    if len(r): xw[y] = xf[y] + r[0]
print('hinge rows', int((xw > 0).sum()), 'gap px median', np.median((xw - xf)[xw > 0]))
mW = w5 & ok & (xx >= xw[:, None] + 30) & (xx < xw[:, None] + 30 + D) & (xw[:, None] > 0)
mF = fl & ok & (xx <= xf[:, None] - 30) & (xx > xf[:, None] - 30 - D) & (xf[:, None] > 0)
def prof_rows(m):
    n = m.sum(1); p = np.where(n >= 80, (h * m).sum(1) / np.maximum(n, 1), np.nan); return p
pW = prof_rows(mW)
def prof_rot(m, phi, yc, xc, n_min=80):
    ys, xs = np.nonzero(m); t = -(xs - xc) * np.sin(np.radians(phi)) + (ys - yc) * np.cos(np.radians(phi)); k = np.round(t).astype(int) + 2000
    sm = np.bincount(k, h[ys, xs], minlength=4000); n = np.bincount(k, minlength=4000); return np.where(n >= n_min, sm / np.maximum(n, 1), np.nan)
def xcorr(a, b, lags):
    out = []
    for L in lags:
        bb = np.roll(b, L); 
        if L > 0: bb[:L] = np.nan
        elif L < 0: bb[L:] = np.nan
        m = np.isfinite(a) & np.isfinite(bb)
        out.append(np.corrcoef(a[m], bb[m])[0, 1] if m.sum() > 150 else np.nan)
    return np.array(out)
fig, ax = plt.subplots(4, 1, figsize=(16, 14)); k = 0
for (ya, yb, lab) in [(1250, 1900, 'row2 band'), (1900, 2550, 'row3 band'), (2500, 3150, 'row4 band'), (1250, 3150, 'all')]:
    mb = mF & (yy + Y0 >= ya) & (yy + Y0 < yb); 
    if mb.sum() < 20000: print(lab, 'flank px', int(mb.sum()), 'skipped'); continue
    yc = (ya + yb) / 2 - Y0; xc = np.nonzero(mb)[1].mean()
    phis = np.arange(-20, 12.01, 0.5); S = [np.nanvar(prof_rot(mb, p, yc, xc)) for p in phis]; pb = phis[int(np.nanargmax(S))]
    # W5 sharpness for comparison
    mwb = mW & (yy + Y0 >= ya) & (yy + Y0 < yb); Sw = [np.nanvar(prof_rot(mwb, p, yc, xc)) for p in phis]; pwb = phis[int(np.nanargmax(Sw))]
    pF = prof_rot(mb, pb, yc, xc)           # index 2000 = row yc at column xc
    # fibre through the hinge point of row yc: its t on the flank, measured at x = xf[yc]: t = -(xf-xc) sin(phi)  -> lag expected if the sheet were continuous there
    a = np.full(4000, np.nan); a[2000 - int(yc):2000 - int(yc) + H] = np.where((np.arange(H) + Y0 >= ya - 200) & (np.arange(H) + Y0 < yb + 200), pW, np.nan)
    lags = np.arange(-400, 401); c = xcorr(a, pF, lags); j = int(np.nanargmax(c)); cs = np.sort(c[np.isfinite(c)])
    yci = int(yc); texp = -(xf[yci] - xc) * np.sin(np.radians(pb)) if xf[yci] > 0 else np.nan
    print('%-9s flank px %7d best angle %+5.1f (sharpness %.3f ; at 0 deg %.3f) | W5 best angle %+5.1f (%.3f) | xcorr max %.3f at lag %+4d px (2nd best outside +-15 px: %.3f ; p99 %.3f) ; lag expected for a continuous seam at the band centre %+.0f' % (
        lab, mb.sum(), pb, np.nanmax(S), S[list(phis).index(0.0)], pwb, np.nanmax(Sw), c[j], lags[j], np.nanmax(np.where(np.abs(lags - lags[j]) > 15, c, -1)), cs[int(0.99 * len(cs))], texp))
    ax[k].plot(lags, c); ax[k].set_title('%s : cross-correlation flank barcode (angle %+.1f) vs W5 barcode ; max %.2f at %+d px' % (lab, pb, c[j], lags[j])); ax[k].grid(alpha=.3); k += 1
plt.tight_layout(); plt.savefig('view/d2_barcode_proto_%d-%d_D%d.png' % (PL[0], PL[1], D), dpi=70)
