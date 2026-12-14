#!/usr/bin/env python3
"""extend.py GEOM_IN.npz OUT_PREFIX r0,r1,c0,c1 [--iters 8] [--band 40] [--half 16]
Extend a surface (Q, N, valid on a pixel canvas, 1 px = 1 voxel) beyond its edge inside the box r0:r1, c0:c1, following the same lamella
under thin gaps / contacts. Each iteration: (1) local affine extrapolation of the 3D position from the known pixels (Gaussian-weighted
least squares, sigma 30 px), (2) rendering of a thin CT slab around the prediction, (3) snapping on the nearest lamella top
(dark gap minimum then rising edge; accepted even when the gap is 1 voxel), (4) acceptance by continuity. No ink information is used.
Writes OUT_geom.npz (Q, N, valid, support=interface measured, new=pixels added, it=iteration of acquisition)."""
import sys, os, argparse
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']: os.environ[k] = '4'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import ndimage as ndi
import ct
ap = argparse.ArgumentParser(); ap.add_argument('geom'); ap.add_argument('out'); ap.add_argument('box'); ap.add_argument('--iters', type=int, default=8); ap.add_argument('--band', type=int, default=40)
ap.add_argument('--half', type=int, default=16); ap.add_argument('--sig', type=float, default=30.0); ap.add_argument('--maxh', type=float, default=5.0); ap.add_argument('--prom', type=float, default=12.0)
ap.add_argument('--fill', type=float, default=0.25); ap.add_argument('--slope', action='store_true'); ap.add_argument('--maxslope', type=float, default=0.6)
a = ap.parse_args()
g = np.load(a.geom); R0, R1, C0, C1 = map(int, a.box.split(','))
Q = g['Q'][:, R0:R1, C0:C1].astype(np.float64); N = g['N'][:, R0:R1, C0:C1].astype(np.float64); K = g['valid'][R0:R1, C0:C1].copy(); S = g['support'][R0:R1, C0:C1].copy()
H, W = K.shape; K0 = K.copy(); itmap = np.zeros((H, W), np.int16); rr, cc = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing='ij')
gf = lambda x: ndi.gaussian_filter(x, a.sig, mode='constant', truncate=3.0)
def predict(K, Q, N):
    """Gaussian-weighted local affine fit of Q(r,c) on known pixels, evaluated everywhere."""
    k = K.astype(np.float64); s0 = gf(k); m = s0 > 1e-3
    s0s = np.where(m, s0, 1); mr = gf(k * rr) / s0s; mc = gf(k * cc) / s0s
    vrr = gf(k * rr * rr) / s0s - mr * mr; vcc = gf(k * cc * cc) / s0s - mc * mc; vrc = gf(k * rr * cc) / s0s - mr * mc
    det = vrr * vcc - vrc * vrc; ok = m & (det > 1.0)
    dets = np.where(ok, det, 1)
    P = np.zeros_like(Q)
    for j in range(3):
        q = np.where(K, Q[j], 0); mq = gf(q) / s0s; crq = gf(q * rr) / s0s - mr * mq; ccq = gf(q * cc) / s0s - mc * mq
        br = (vcc * crq - vrc * ccq) / dets; bc = (vrr * ccq - vrc * crq) / dets
        P[j] = mq + br * (rr - mr) + bc * (cc - mc)
    Np = np.stack([gf(np.where(K, N[j], 0)) for j in range(3)]); Np /= np.maximum(np.linalg.norm(Np, axis=0), 1e-9)
    return P, Np, ok, s0
def render(P, Np, mask, half):
    """slab (2*half+1, H, W) around P along Np (index increasing INTO the papyrus = -N), only where mask. 2D blocks keep the CT boxes small."""
    out = np.zeros((2 * half + 1, H, W), np.uint8); B = 320
    for r0 in range(0, H, B):
        for c0 in range(0, W, B):
            mk = mask[r0:r0 + B, c0:c0 + B]
            if not mk.any(): continue
            ys, xs = np.nonzero(mk); y0, y1, x0, x1 = ys.min() + r0, ys.max() + 1 + r0, xs.min() + c0, xs.max() + 1 + c0
            pb = P[:, y0:y1, x0:x1]; nb = Np[:, y0:y1, x0:x1]; mb = mask[y0:y1, x0:x1]
            ends = np.concatenate([(pb - half * nb)[:, mb], (pb + half * nb)[:, mb]], 1); lo = np.floor(ends.min(1) - 3).astype(int); hi = np.ceil(ends.max(1) + 4).astype(int)
            if np.prod(hi - lo) > 1.5e9: continue
            blk = ct.load(lo, hi, quiet=True)
            for i in range(2 * half + 1):
                pts = pb - (i - half) * nb - lo[:, None, None]
                v = ndi.map_coordinates(blk, pts, order=1, mode='constant', cval=0, prefilter=False)
                out[i, y0:y1, x0:x1] = np.where(mb, np.clip(v + .5, 0, 255), out[i, y0:y1, x0:x1])
    return out
def snap(st, mask, half, prom):
    """nearest lamella top around the prior (plane `half`): returns h (signed, + = into papyrus), found"""
    n = st.shape[0]; G = np.stack([ndi.gaussian_filter(st[i].astype(np.float32), 1.2) for i in range(n)]); z0 = half
    mx = lambda lo, hi: G[max(lo, 0):min(hi, n - 1) + 1].max(0)
    dmin = np.full((H, W), np.nan, np.float32); gmin = np.zeros((H, W), np.float32); bmax = np.zeros((H, W), np.float32)
    for d in sorted(range(-half + 5, half - 6), key=lambda d: abs(d + 1.5)):
        i = z0 + d; v = G[i]; bm = mx(i + 1, i + 4); am = mx(i - 4, i - 1)
        c = (v <= G[i - 1]) & (v <= G[i + 1]) & (bm - v >= prom) & ((v < 92) | (am - v >= 8)) & np.isnan(dmin) & mask
        dmin[c] = d; gmin[c] = v[c]; bmax[c] = bm[c]
    found = np.isfinite(dmin); L = np.where(gmin < 85, 100.0, 0.5 * (gmin + bmax)); h = np.full((H, W), np.nan, np.float32)
    di = np.where(found, dmin, 0).astype(np.int64); prev = np.take_along_axis(G, (z0 + di)[None], 0)[0]
    for s in range(1, 6):
        cur = np.take_along_axis(G, np.clip(z0 + di + s, 0, n - 1)[None], 0)[0]
        c = found & np.isnan(h) & (prev < L) & (cur >= L); h[c] = (di + s - 1 + (L - prev) / np.maximum(cur - prev, 1e-3))[c]; prev = cur
    return h, np.isfinite(h)
def nconv(x, m, sig):
    a_ = ndi.gaussian_filter(np.where(m, x, 0).astype(np.float32), sig); b_ = ndi.gaussian_filter(m.astype(np.float32), sig); return a_ / np.maximum(b_, 1e-6), b_
def slopes(st, half):
    """local slope of the layering around the central plane: depth = sr*row + sc*col (structure tensor, least squares)."""
    n = st.shape[0]; lo, hi = max(0, half - 6), min(n, half + 7)
    V = np.stack([ndi.gaussian_filter(st[i].astype(np.float32), 1.0) for i in range(lo, hi)])
    gi = np.gradient(V, axis=0); gr = np.gradient(V, axis=1); gc = np.gradient(V, axis=2)
    sm = lambda x: ndi.gaussian_filter(x.sum(0), 6.0)
    Jii = sm(gi * gi) + 1e-3; sr = -sm(gr * gi) / Jii; sc = -sm(gc * gi) / Jii
    coh = Jii / (Jii + sm(gr * gr) + sm(gc * gc))
    return np.clip(sr, -a.maxslope, a.maxslope), np.clip(sc, -a.maxslope, a.maxslope), coh
for it in range(1, a.iters + 1):
    P, Np, ok, s0 = predict(K, Q, N)
    dist, (ir, ic) = ndi.distance_transform_edt(~K, return_indices=True); cand = (~K) & (dist <= a.band) & ok
    if cand.sum() < 500: print('no more candidates'); break
    din = ndi.distance_transform_edt(K); rmask = ((dist <= a.band + 8) & (din <= 14)) & ok & (s0 > 1e-3)
    st = render(P, Np, rmask, a.half)
    if a.slope:
        sr, sc, coh = slopes(st, a.half); h0 = np.where(cand, sr * (rr - ir) + sc * (cc - ic), 0.0).astype(np.float32); h0 = np.clip(h0, -6, 6)
        h0 = np.where(cand, ndi.gaussian_filter(h0, 2.0), 0)
        sh = np.rint(h0).astype(np.int64); n = st.shape[0]
        st2 = np.stack([np.take_along_axis(st, np.clip(i + sh, 0, n - 1)[None], 0)[0] for i in range(n)])
    else:
        h0 = np.zeros((H, W), np.float32); sh = np.zeros((H, W), np.int64); st2 = st
    h, found = snap(st2, cand, a.half, a.prom)
    e = h + sh - h0                                   # residual of the measured top relative to the slope-guided prior
    found &= np.abs(e) <= a.maxh
    base = K | found; ee = np.where(found, e, 0); e8, w8 = nconv(ee, base, 8.0)
    found &= np.abs(e - e8) <= 2.0
    em = np.where(found, ndi.median_filter(np.where(found, e, e8), 3), 0)
    base = K | found; e4, w4 = nconv(em, base, 4.0); e12, w12 = nconv(em, base, 12.0)
    acc = cand & (found | (w12 > a.fill))
    lab, nl = ndi.label(acc | K); keep = np.zeros(nl + 1, bool); keep[np.unique(lab[K])] = True; acc &= keep[lab]
    hfin = h0 + np.where(w4 > 0.3, e4, e12)
    Q[:, acc] = (P - hfin[None] * Np)[:, acc]; N[:, acc] = Np[:, acc]; K |= acc; S |= (acc & found); itmap[acc] = it
    print('iter', it, 'candidates', int(cand.sum()), 'measured %.3f' % (found[cand].mean()), 'accepted', int(acc.sum()), 'total new mm2 %.2f' % ((K & ~K0).sum() * 9.362e-3 ** 2),
          'measured new mm2 %.2f' % ((S & ~K0).sum() * 9.362e-3 ** 2), '|h0| p50/p95 %.2f %.2f' % tuple(np.percentile(np.abs(h0[cand]), [50, 95])), flush=True)
Qf = g['Q'].copy(); Nf = g['N'].copy(); Vf = g['valid'].copy(); Sf = g['support'].copy(); newf = np.zeros_like(Vf); itf = np.zeros(Vf.shape, np.int16)
Qf[:, R0:R1, C0:C1] = Q; Nf[:, R0:R1, C0:C1] = N.astype(np.float16); Vf[R0:R1, C0:C1] = K; Sf[R0:R1, C0:C1] = S; newf[R0:R1, C0:C1] = K & ~K0; itf[R0:R1, C0:C1] = itmap
np.savez_compressed(a.out + '_geom.npz', Q=Qf.astype(np.float32), N=Nf, valid=Vf, support=Sf, new=newf, it=itf)
print('EXTEND_DONE', a.out, ct.STATS, flush=True)
