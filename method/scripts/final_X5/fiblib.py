"""fiblib.py : fibre-weave measurements on a plane of a flattened CT stack (no ink input).
Line direction angles are in image coordinates, degrees, 0 = along +x (rows of writing), positive = descending to the right (y down)."""
import numpy as np
from scipy import ndimage as ndi

def hp(img, valid, s_lo=1.5, s_hi=12.0):
    """band-pass of the CT plane inside valid (normalised convolution), zero outside."""
    v = valid.astype(np.float32); a = np.where(valid, img, 0).astype(np.float32)
    lo = ndi.gaussian_filter(a, s_lo) / np.maximum(ndi.gaussian_filter(v, s_lo), 1e-3)
    hi = ndi.gaussian_filter(a, s_hi) / np.maximum(ndi.gaussian_filter(v, s_hi), 1e-3)
    return np.where(valid, lo - hi, 0).astype(np.float32)

def grad(img, valid, sig=2.0):
    g = ndi.gaussian_filter(np.where(valid, img, 0).astype(np.float32), sig) / np.maximum(ndi.gaussian_filter(valid.astype(np.float32), sig), 1e-3)
    gy = ndi.sobel(g, 0) / 8; gx = ndi.sobel(g, 1) / 8; m = ndi.binary_erosion(valid, iterations=int(3 * sig) + 2)
    return gx, gy, m

def family_angle(gx, gy, m, centre=0.0, half=30.0, iters=4, wclip=None):
    """direction (deg) of the family of lines whose direction lies within +-half of `centre` (iteratively re-centred).
    Returns angle, coherence (0..1), weight share of the family."""
    w = np.hypot(gx, gy)[m]; 
    if w.size < 500: return np.nan, 0.0, 0.0
    if wclip is None: wclip = np.percentile(w, 99)
    w = np.minimum(w, wclip); phi = np.degrees(np.arctan2(gy[m], gx[m])) + 90.0        # line direction = gradient direction + 90
    c = centre
    for it in range(iters):
        d = ((phi - c + 90) % 180) - 90; s = np.abs(d) < half
        if s.sum() < 200: return np.nan, 0.0, 0.0
        z = (w[s] * np.exp(2j * np.radians(d[s]))).sum() / w[s].sum(); c = c + np.degrees(np.angle(z)) / 2
    return float(((c + 90) % 180) - 90) if abs(centre) < 45 else float(c), float(abs(z)), float(w[s].sum() / w.sum())

def angle_map(gx, gy, m, centre=0.0, half=30.0, block=320, step=80):
    H, W = m.shape; ys = np.arange(0, H - block + 1, step); xs = np.arange(0, W - block + 1, step)
    A = np.full((len(ys), len(xs)), np.nan, np.float32); C = np.zeros(A.shape, np.float32); F = np.zeros(A.shape, np.float32); wc = np.percentile(np.hypot(gx, gy)[m], 99)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            mm = m[y:y + block, x:x + block]
            if mm.mean() < 0.5: continue
            A[i, j], C[i, j], F[i, j] = family_angle(gx[y:y + block, x:x + block], gy[y:y + block, x:x + block], mm, centre, half, wclip=wc)
    return A, C, F, ys + block // 2, xs + block // 2
