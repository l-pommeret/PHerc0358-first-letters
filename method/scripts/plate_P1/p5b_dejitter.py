"""p5b_dejitter.py : remove the section-to-section jitter of the arclength origin in keep/curves.npz. Each section curve is slid along itself by the
median tangential offset to the average of its neighbours (Gaussian sigma 4 along c), iterated; the surface itself is unchanged, only its
parametrisation. Output keep/curves_dj.npz (same format)."""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
K = '/dev/shm/pommeret_fable0358_plaque/keep/'
g = np.load(K + 'curves.npz'); P = g['P'].astype(np.float64); L = g['L'].copy(); nc, ns, _ = P.shape; sg = np.arange(ns, dtype=np.float64); tot = np.zeros(nc)
def csmooth(P, sig):
    m = np.isfinite(P[..., 0]); w = ndi.gaussian_filter1d(m.astype(np.float64), sig, axis=0, mode='nearest')
    out = np.stack([ndi.gaussian_filter1d(np.where(m, P[..., k], 0), sig, axis=0, mode='nearest') / np.maximum(w, 1e-6) for k in range(2)], -1); out[w < 0.3] = np.nan; return out
for it in range(8):
    Pm = csmooth(P, 4.0); t = np.gradient(Pm, axis=1); t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-9)
    off = ((P - Pm) * t).sum(-1); m = np.nanmedian(off, axis=1); m = np.nan_to_num(m); tot += m
    for i in range(nc):
        if abs(m[i]) < 1e-3: continue
        row = P[i]; f = np.isfinite(row[:, 0])
        if f.sum() < 10: continue
        new = np.full_like(row, np.nan); src = sg - 0.8 * m[i]   # new(s) = old(s - m): slide back by m (damped)
        lo, hi = sg[f][0], sg[f][-1]; ok = (src >= lo) & (src <= hi)
        for k in range(2): new[ok, k] = np.interp(src[ok], sg[f], row[f, k])
        # keep internal NaN gaps as gaps
        gap = np.interp(src, sg, (~f).astype(float)) > 0.5; new[gap] = np.nan
        P[i] = new; L[i] = L[i][np.clip(np.round(src).astype(int), 0, ns - 1)]
    print('iteration', it, 'tangential offsets |m|: median %.2f p90 %.2f max %.2f voxels' % tuple(np.percentile(np.abs(m), [50, 90, 100])), flush=True)
L[~np.isfinite(P[..., 0])] = 0
print('total slide per section: median |.| %.2f p90 %.2f max %.2f' % tuple(np.percentile(np.abs(tot), [50, 90, 100])))
np.savez_compressed(K + 'curves_dj.npz', P=P.astype(np.float32), L=L, box=g['box'], slide=tot)
