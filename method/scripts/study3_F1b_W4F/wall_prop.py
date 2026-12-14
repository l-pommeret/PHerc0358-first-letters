"""wall_prop.py FV.npy TRACES.npz KEY OUT.npz : propagate the traced section curve of the F1 lamella (interface on its air side) from section
v = 0 to all sections of the resampled volume FV[v, t, s]. Each curve point moves along its in-plane normal to the nearest air->papyrus
interface of the next section (search +-4 px); points without interface (contacts) follow their neighbours; arc-length spacing is restored at
each step. CT only. The result is checked afterwards against the independent F1 chart on their common part."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flib import *
from scipy import ndimage as ndi
FV = np.load(sys.argv[1], mmap_mode='r'); fr = np.load(sys.argv[1].replace('.npy', '_frame.npz')); s0, t0, v0 = float(fr['s0']), float(fr['t0']), int(fr['v0'])
z = np.load(sys.argv[2]); pts = z[sys.argv[3]]; out = sys.argv[4]; zs0, zt0 = float(z['s0']), float(z['t0'])
last = np.nonzero(pts[:, 2] > 0)[0][-1]; pts = pts[:last + 1]
xs = ndi.gaussian_filter1d(pts[:, 0], 4, mode='nearest') + zs0; ts = ndi.gaussian_filter1d(pts[:, 1], 4, mode='nearest') + zt0
L = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(ts)))]; U = int(L[-1]); u = np.arange(U, dtype=np.float64); S0 = np.interp(u, L, xs); T0 = np.interp(u, L, ts)
NV = FV.shape[0]; Sall = np.full((NV, U), np.nan, np.float32); Tall = np.full((NV, U), np.nan, np.float32); Fall = np.zeros((NV, U), bool)
ks = np.arange(-4.0, 4.01, 0.5); Tm = 100.0
def step(I, S, T):
    tx = np.gradient(ndi.gaussian_filter1d(S, 3, mode='nearest')); ty = np.gradient(ndi.gaussian_filter1d(T, 3, mode='nearest')); nr = np.maximum(np.hypot(tx, ty), 1e-6); tx /= nr; ty /= nr; ax_, ay_ = ty, -tx
    X = (S[:, None] + ks[None] * ax_[:, None] - s0).astype(np.float32); Y = (T[:, None] + ks[None] * ay_[:, None] - t0).astype(np.float32)
    pr = cv2.remap(I, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    cr = (pr[:, :-3] >= Tm) & (pr[:, 1:-2] < Tm) & (pr[:, 3:] < 95)
    kk = ks[None, :-3] + 0.5 * (pr[:, :-3] - Tm) / np.maximum(pr[:, :-3] - pr[:, 1:-2], 1e-3); kk = np.where(cr, kk, np.inf)
    j = np.abs(kk).argmin(1); off = kk[np.arange(len(S)), j]; found = np.isfinite(off) & (np.abs(off) <= 4.0)
    inside = (X[:, 8] > 3) & (X[:, 8] < I.shape[1] - 4) & (Y[:, 8] > 3) & (Y[:, 8] < I.shape[0] - 4); found &= inside
    if found.sum() > 20:
        o = np.where(found, off, 0.0); med = ndi.median_filter(np.where(found, off, np.nan_to_num(np.interp(np.arange(len(S)), np.nonzero(found)[0], off[found]))), 9, mode='nearest')
        found &= np.abs(off - med) < 2.0                                 # reject isolated jumps
        idx = np.nonzero(found)[0]
        if len(idx) > 20:
            full = np.interp(np.arange(len(S)), idx, off[idx]); dist = np.abs(np.arange(len(S)) - idx[np.clip(np.searchsorted(idx, np.arange(len(S))), 0, len(idx) - 1)])
            dist = np.minimum(dist, np.abs(np.arange(len(S)) - idx[np.clip(np.searchsorted(idx, np.arange(len(S))) - 1, 0, len(idx) - 1)]))
            full = np.where(found, full, full * np.clip(1 - dist / 120.0, 0, 1)); full = ndi.gaussian_filter1d(full, 2, mode='nearest')
            S = S + 0.85 * full * ax_; T = T + 0.85 * full * ay_
    # restore unit arc-length spacing with zero mean tangential slip
    Lc = np.r_[0, np.cumsum(np.hypot(np.diff(S), np.diff(T)))]; o = np.mean(Lc - np.arange(len(S))); q = np.clip(np.arange(len(S)) + o, 0, Lc[-1])
    S2 = np.interp(q, Lc, S); T2 = np.interp(q, Lc, T)
    return S2, T2, found
i0 = 0 - v0
for direction in (1, -1):
    S, T = S0.copy(), T0.copy()
    rng_ = range(i0, NV) if direction == 1 else range(i0 - 1, -1, -1)
    for i in rng_:
        I = gb(np.asarray(FV[i]).astype(np.float32), 1.0); S, T, f = step(I, S, T)
        if i == i0: S, T, f = step(I, S, T)
        Sall[i] = S; Tall[i] = T; Fall[i] = f
        if (i - i0) % 100 == 0: print('v', i + v0, 'found frac', round(float(f.mean()), 2), 'end (s,t)', S[-1].round(0), T[-1].round(0), flush=True)
np.savez_compressed(out, S=Sall, T=Tall, found=Fall, v0=v0, **{k: fr[k] for k in ('p0', 'd', 'n', 'c')})
print('PROP_DONE found overall', Fall.mean())
