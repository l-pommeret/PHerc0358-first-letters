"""Per-pixel air->papyrus interface tracking inside a rendered stack, and re-centring of the stack on it.
Stack convention: index increases INTO the papyrus; air (dark) lies at lower indices of the written face."""
import numpy as np
from scipy import ndimage as ndi

def crossings(G, T=100.0, Tair=92.0, nair=2):
    """G: float32 smoothed stack (D,H,W). Returns bool (D,H,W): True at k if G[k-1]<T<=G[k] and the nair planes before k are air."""
    D = G.shape[0]
    C = np.zeros(G.shape, bool)
    C[1:] = (G[:-1] < T) & (G[1:] >= T)
    air = G < Tair
    ok = np.ones(G.shape, bool)
    for j in range(1, nair + 1):
        sh = np.zeros(G.shape, bool); sh[j:] = air[:-j]; ok &= sh
    return C & ok

def pick(C, G, prior, T=100.0, maxd=None):
    """nearest crossing to prior (H,W float). Returns sub-plane position (nan if none)."""
    D, H, W = C.shape
    best = np.full((H, W), np.nan, np.float32); bd = np.full((H, W), np.inf, np.float32)
    for k in range(1, D):
        c = C[k]
        if not c.any(): continue
        den = np.maximum(G[k] - G[k - 1], 1e-3)
        sub = (k - 1) + np.clip((T - G[k - 1]) / den, 0, 1)
        d = np.abs(sub - prior)
        upd = c & (d < bd)
        best[upd] = sub[upd]; bd[upd] = d[upd]
    if maxd is not None:
        best[bd > maxd] = np.nan
    return best

def fill_smooth(h, valid, sigma):
    """normalized-convolution smoothing of h (nan = missing) restricted to valid."""
    m = np.isfinite(h) & valid
    a = ndi.gaussian_filter(np.where(m, h, 0).astype(np.float32), sigma)
    w = ndi.gaussian_filter(m.astype(np.float32), sigma)
    out = a / np.maximum(w, 1e-4)
    out[w < 1e-3] = np.nan
    return out

def track(stack, valid, centre, T=100.0, Tair=92.0, nair=2, iters=4, sig_lat=1.5, maxjump=3.0, sig_prior=(24, 12, 6, 4)):
    G = np.empty(stack.shape, np.float32)
    for k in range(stack.shape[0]):
        G[k] = ndi.gaussian_filter(stack[k].astype(np.float32), sig_lat)
    C = crossings(G, T, Tair, nair)
    prior = np.full(stack.shape[1:], float(centre), np.float32)
    for it in range(iters):
        h = pick(C, G, prior, T, maxd=(12 if it == 0 else 6))
        s = fill_smooth(h, valid, sig_prior[min(it, len(sig_prior) - 1)])
        # global fill of holes far from any data
        if np.isnan(s).any():
            s2 = fill_smooth(h, valid, 60); s = np.where(np.isnan(s), s2, s); s = np.where(np.isnan(s), centre, s)
        prior = s.astype(np.float32)
    h = pick(C, G, prior, T, maxd=maxjump)
    found = np.isfinite(h)
    # final height: measured where found, smooth prior elsewhere; light smoothing to remove voxel jitter
    hh = np.where(found, h, prior)
    hh = ndi.gaussian_filter(hh, 1.0)
    return hh.astype(np.float32), found, prior

def recentre(stack, h, half):
    """resample each column so that plane `half` of the output sits at depth h (linear interp, edge clamp)."""
    D, H, W = stack.shape
    out = np.empty((2 * half + 1, H, W), np.uint8)
    for j in range(-half, half + 1):
        pos = np.clip(h + j, 0, D - 1.001)
        k0 = np.floor(pos).astype(np.int64); f = (pos - k0).astype(np.float32)
        a = np.take_along_axis(stack, k0[None], 0)[0].astype(np.float32)
        b = np.take_along_axis(stack, (k0 + 1)[None], 0)[0].astype(np.float32)
        out[j + half] = np.clip(a * (1 - f) + b * f + 0.5, 0, 255).astype(np.uint8)
    return out
