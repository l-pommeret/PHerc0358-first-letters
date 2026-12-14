"""pile.py : tools to follow a papyrus lamella through the pile by flattening the CT layering (CT only, no ink input).

 render_slab : CT resampled along the normals of a guide surface on a stride-ST node grid (index increasing INTO the papyrus = towards -N).
 slopes      : structure tensor of the slab -> slope of the layering (depth index per node step along y and x), averaged over the pile
               (Gaussian sigma `sk` voxels in depth, `sl` nodes laterally), sampled on a coarse grid (every CS nodes, every 2 planes), with its energy.
 solve       : least-squares horizon h(y, x) on the coarse grid that follows the slopes (Gauss-Newton: slopes re-read at the current depth),
               Dirichlet values where the surface is known ; robust (Huber) re-weighting.
 candidates  : air->papyrus crossings (class 1) and dark joints (class 2), from grow.py of fable0358_deroule (unchanged criteria).
"""
import sys, os, time
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']: os.environ.setdefault(k, '4')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, numba as nb
from scipy import ndimage as ndi
import scipy.sparse as sp, scipy.sparse.linalg as spl
T0 = '/dev/shm/pommeret_fable0358_geom'; MM = 9.362e-3; MM2 = MM * MM
NPROC = int(os.environ.get('NPROC', '12')); ST = 2

_R = {}
def _job(rc):
    import ct
    r, c, B = rc; st = _R['st']; Pb = _R['P'][:, r:r + B:st, c:c + B:st]; Nb = _R['N'][:, r:r + B:st, c:c + B:st]; m = _R['band'][r:r + B:st, c:c + B:st]; half = _R['half']; D = 2 * half + 1
    KS = _R.get('KS', 0); res = np.zeros((D,) + m.shape, np.uint8); gs = np.zeros((3, len(range(0, D, KS))) + m.shape, np.int8) if KS else None
    if not m.any(): return r, c, res, gs
    p = Pb[:, m].astype(np.float32); n = Nb[:, m].astype(np.float32); ends = np.concatenate([p + half * n, p - half * n], axis=1); lo = np.maximum(np.floor(ends.min(1)).astype(int) - 5, 0); hi = np.ceil(ends.max(1)).astype(int) + 6
    if np.prod((hi - lo).astype(np.float64)) > 3e9: return r, c, res, gs
    vol = ct.load(lo, hi, quiet=True); q0 = p - lo[:, None].astype(np.float32)
    for k in range(D):
        res[k][m] = np.clip(ndi.map_coordinates(vol, q0 - (k - half) * n, order=1, mode='constant', cval=0, prefilter=False, output=np.float32) + .5, 0, 255).astype(np.uint8)
    if KS:      # gradient of the CT in NATIVE voxel axes (z, y, x), Gaussian derivative sigma 1.2 voxel, sampled at the slab points
        vf = vol.astype(np.float32); del vol
        for a, o in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
            g = ndi.gaussian_filter(vf, 1.2, order=o, mode='nearest', truncate=3.0)
            for i, k in enumerate(range(0, D, KS)):
                gs[a, i][m] = np.clip(np.round(4.0 * ndi.map_coordinates(g, q0 - (k - half) * n, order=1, mode='nearest', prefilter=False, output=np.float32)), -127, 127).astype(np.int8)
            del g
    return r, c, res, gs

def render_slab(P, N, band, half, st=ST, B=256, out=None, KS=0, quiet=True):
    """slab of 2*half+1 planes around P on the stride-st node grid of the canvas (node (a, b) = pixel (a*st, b*st)), index increasing INTO the papyrus.
    KS > 0: also returns GS (3, D/KS, Hs, Ws) int8 = 4 x gradient of the CT along the native z, y, x axes at the slab points (every KS planes)."""
    from multiprocessing import get_context
    H, W = band.shape; Hs = (H + st - 1) // st; Ws = (W + st - 1) // st; D = 2 * half + 1
    S = np.zeros((D, Hs, Ws), np.uint8) if out is None else np.lib.format.open_memmap(out, mode='w+', dtype='u1', shape=(D, Hs, Ws))
    GS = np.zeros((3, len(range(0, D, KS)), Hs, Ws), np.int8) if KS else None
    _R.update(P=P, N=N, band=band, half=half, st=st, KS=KS)
    jobs = [(r, c, B) for r in range(0, H, B) for c in range(0, W, B) if band[r:r + B:st, c:c + B:st].any()]
    t = time.time()
    with get_context('fork').Pool(NPROC) as pool:
        for i, (r, c, res, gs) in enumerate(pool.imap_unordered(_job, jobs, chunksize=1)):
            S[:, r // st:r // st + res.shape[1], c // st:c // st + res.shape[2]] = res
            if KS: GS[:, :, r // st:r // st + res.shape[1], c // st:c // st + res.shape[2]] = gs
            if not quiet and i % 50 == 0: print('  render', i, '/', len(jobs), '%.0fs' % (time.time() - t), flush=True)
    for k in ('P', 'N', 'band'): _R.pop(k, None)
    return (S, GS) if KS else S

def _s3_chunk(args):
    a0, a1, ov, sk, sl, CS = args; GS = _R['GS']; H = GS.shape[2]; A0 = max(0, a0 - ov); A1 = min(H, a1 + ov)
    g = GS[:, :, A0:A1].astype(np.float32) * 0.25; sm = lambda a: ndi.gaussian_filter(a, (sk, sl, sl)); sel = (slice(None), slice(a0 - A0, a1 - A0, CS), slice(None, None, CS))
    out = [sm(g[i] * g[j])[sel] for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))]
    return (a0,) + tuple(out)

def slopes3d(GS, Pn, Nn, half, sk=4.0, sl=4.0, CS=4, KS=2, chunk=256):
    """slopes of the CT layering in slab coordinates from the NATIVE 3-D structure tensor (no aliasing, any tilt).
    GS: gradients at the slab points (render_slab) ; Pn, Nn: guide positions and slab axis on the node grid.
    The tensor is averaged over the pile (sigma sk voxels in depth, sl nodes laterally) ; its principal eigenvector n3 is the normal of the layering ;
    a point of the slab is X = P(y, x) - (k - half) N, so the layering satisfies dk/dy = (dX/dy . n3) / (N . n3).
    Returns ty, tx (depth index per node step), E (energy of the layering), on the coarse grid (every KS planes, every CS nodes)."""
    from multiprocessing import get_context
    _, Dk, H, W = GS.shape; _R['GS'] = GS; ov = int(3 * sl) + 2; chunk = max(CS, chunk - chunk % CS); jobs = [(a, min(H, a + chunk), ov, sk / KS, sl, CS) for a in range(0, H, chunk)]
    Hc = len(range(0, H, CS)); Wc = len(range(0, W, CS)); J = np.zeros((6, Dk, Hc, Wc), np.float32)
    with get_context('fork').Pool(min(NPROC, len(jobs))) as pool:
        for r in pool.imap_unordered(_s3_chunk, jobs, chunksize=1):
            i0 = r[0] // CS
            for q in range(6): J[q][:, i0:i0 + r[1].shape[1]] = r[q + 1]
    _R.pop('GS', None)
    zz, zy, zx, yy, yx, xx = J; Nc = Nn[:, ::CS, ::CS].astype(np.float32); Pc = Pn[:, ::CS, ::CS].astype(np.float32)
    v0 = np.broadcast_to(Nc[0], zz.shape).copy(); v1 = np.broadcast_to(Nc[1], zz.shape).copy(); v2 = np.broadcast_to(Nc[2], zz.shape).copy()      # start on the slab axis
    for it in range(24):
        w0 = zz * v0 + zy * v1 + zx * v2; w1 = zy * v0 + yy * v1 + yx * v2; w2 = zx * v0 + yx * v1 + xx * v2
        nrm = np.sqrt(w0 * w0 + w1 * w1 + w2 * w2) + 1e-12; v0 = w0 / nrm; v1 = w1 / nrm; v2 = w2 / nrm
    l1 = zz * v0 * v0 + yy * v1 * v1 + xx * v2 * v2 + 2 * (zy * v0 * v1 + zx * v0 * v2 + yx * v1 * v2); tr = zz + yy + xx; E = np.maximum(l1 - 0.5 * (tr - l1), 0)
    del J, zz, zy, zx, yy, yx, xx
    f = np.isfinite(Pc[0]) & np.isfinite(Nc[0]); Pz = np.where(f, Pc, 0); Nz = np.where(f, Nc, 0)
    grad = lambda A, ax: np.stack([np.gradient(A[c], axis=ax) for c in range(3)]) / CS          # per node step
    ey = grad(Pz, 0); ex = grad(Pz, 1); ny = grad(Nz, 0); nx = grad(Nz, 1)
    fy = ndi.minimum_filter(f.astype(np.uint8), (3, 1)) > 0; fx = ndi.minimum_filter(f.astype(np.uint8), (1, 3)) > 0
    kk = (np.arange(Dk, dtype=np.float32) * KS - half)[:, None, None]
    den = Nz[0] * v0 + Nz[1] * v1 + Nz[2] * v2; den = np.where(np.abs(den) > 0.15, den, np.where(den < 0, -0.15, 0.15))
    ty = ((ey[0] - kk * ny[0]) * v0 + (ey[1] - kk * ny[1]) * v1 + (ey[2] - kk * ny[2]) * v2) / den
    tx = ((ex[0] - kk * nx[0]) * v0 + (ex[1] - kk * nx[1]) * v1 + (ex[2] - kk * nx[2]) * v2) / den
    ty = np.where(fy, ty, 0); tx = np.where(fx, tx, 0); E = np.where(f, E, 0)
    return np.clip(ty, -20, 20).astype(np.float32), np.clip(tx, -20, 20).astype(np.float32), E.astype(np.float32)

def _slopes_chunk(args):
    a0, a1, ov, sk, sl, CS, KS, stg = args; st = _R['slab']; D, H, W = st.shape; A0 = max(0, a0 - ov); A1 = min(H, a1 + ov)
    G = ndi.gaussian_filter(st[:, A0:A1].astype(np.float32), (1.0, 1.0 / stg + 0.3, 1.0 / stg + 0.3))
    gk = np.gradient(G, axis=0); gy = np.gradient(G, axis=1) / stg; gx = np.gradient(G, axis=2) / stg; del G          # gradients per VOXEL on the three axes
    sm = lambda a: ndi.gaussian_filter(a, (sk, sl, sl)); sel = (slice(None, None, KS), slice(a0 - A0, a1 - A0, CS), slice(None, None, CS))
    out = [sm(gk * gk)[sel], sm(gk * gy)[sel], sm(gk * gx)[sel], sm(gy * gy)[sel], sm(gy * gx)[sel], sm(gx * gx)[sel]]
    return (a0,) + tuple(out)

def slopes(slab, sk=4.0, sl=4.0, CS=4, KS=2, chunk=256, stg=None):
    """coarse volumes (every KS planes, every CS nodes): ty, tx = depth index per NODE step along y / x of the CT layering, from the principal eigenvector of
    the 3-D structure tensor averaged over the pile (total least squares: unbiased when the slab is tilted to the sheet, unlike -Jky/Jkk) ;
    E = largest eigenvalue minus the mean of the two others (energy of the layering) ; coh = (l1 - l2) / l1."""
    from multiprocessing import get_context
    stg = ST if stg is None else stg
    D, H, W = slab.shape; _R['slab'] = slab; ov = int(3 * sl) + 2
    chunk = max(CS, chunk - chunk % CS); jobs = [(a, min(H, a + chunk), ov, sk, sl, CS, KS, stg) for a in range(0, H, chunk)]
    Dk = len(range(0, D, KS)); Hc = len(range(0, H, CS)); Wc = len(range(0, W, CS)); J = np.zeros((6, Dk, Hc, Wc), np.float32)
    with get_context('fork').Pool(min(NPROC, len(jobs))) as pool:
        for r in pool.imap_unordered(_slopes_chunk, jobs, chunksize=1):
            i0 = r[0] // CS
            for q in range(6): J[q][:, i0:i0 + r[1].shape[1]] = r[q + 1]
    _R.pop('slab', None)
    kk, ky, kx, yy, yx, xx = J
    # principal eigenvector by power iteration, started on the depth axis
    v0 = np.ones_like(kk); v1 = np.zeros_like(kk); v2 = np.zeros_like(kk)
    for it in range(24):
        w0 = kk * v0 + ky * v1 + kx * v2; w1 = ky * v0 + yy * v1 + yx * v2; w2 = kx * v0 + yx * v1 + xx * v2
        nrm = np.sqrt(w0 * w0 + w1 * w1 + w2 * w2) + 1e-12; v0 = w0 / nrm; v1 = w1 / nrm; v2 = w2 / nrm
    l1 = kk * v0 * v0 + yy * v1 * v1 + xx * v2 * v2 + 2 * (ky * v0 * v1 + kx * v0 * v2 + yx * v1 * v2); tr = kk + yy + xx
    c = np.where(np.abs(v0) > 0.2, v0, np.where(v0 < 0, -0.2, 0.2))
    ty = -(v1 / c) * stg; tx = -(v2 / c) * stg; E = np.maximum(l1 - 0.5 * (tr - l1), 0); coh = E / np.maximum(l1, 1e-6)
    return ty.astype(np.float32), tx.astype(np.float32), E.astype(np.float32), coh.astype(np.float32)

@nb.njit(cache=False)
def _sample(V, h, KS):
    """V (Dk,Hc,Wc) sampled at depth h (Hc,Wc) (linear in depth)."""
    Dk, H, W = V.shape; o = np.zeros((H, W), np.float32)
    for i in range(H):
        for j in range(W):
            x = h[i, j] / KS
            if not (x == x): x = 0.0
            if x < 0: x = 0.0
            if x > Dk - 1.001: x = Dk - 1.001
            k = int(x); f = x - k; o[i, j] = (1 - f) * V[k, i, j] + f * V[k + 1, i, j]
    return o

def solve(ty, tx, E, h0, pin, dom, CS=4, KS=2, below=4.0, niter=8, e0=20.0, huber=0.5, wpin=None, verbose=False, smooth=0.02, relax=0.7):
    """least-squares horizon on the coarse grid.  h0: initial depth (index units) ; pin: bool, nodes kept at h0 ; dom: bool, nodes solved (pins included).
    Edge (a, b) one coarse step apart: h_b - h_a = CS * 0.5 * (t_a + t_b) read at depth h + below.  Weights E/(E+e0) (min of the two ends), Huber re-weighting."""
    Hc, Wc = h0.shape; h = h0.astype(np.float64).copy(); idx = -np.ones((Hc, Wc), np.int64); free = dom & ~pin; nf = int(free.sum()); idx[free] = np.arange(nf)
    if nf == 0: return h.astype(np.float32), None
    res_y = res_x = None
    for it in range(niter):
        hs = (h + below).astype(np.float32); sy = _sample(ty, hs, KS).astype(np.float64); sx = _sample(tx, hs, KS).astype(np.float64); e = _sample(E, hs, KS).astype(np.float64); w = e / (e + e0)
        rows = []; cols = []; vals = []; rhs = np.zeros(nf); diag = np.zeros(nf)
        resid = []
        for ax in (0, 1):
            if ax == 0: a = (slice(0, Hc - 1), slice(None)); b = (slice(1, Hc), slice(None)); s = CS * 0.5 * (sy[a] + sy[b])
            else: a = (slice(None), slice(0, Wc - 1)); b = (slice(None), slice(1, Wc)); s = CS * 0.5 * (sx[a] + sx[b])
            ok = dom[a] & dom[b] & (free[a] | free[b]); ww = np.minimum(w[a], w[b]) + 1e-4
            r = (h[b] - h[a] - s)
            if it > 0 and huber > 0: ww = ww * np.where(np.abs(r) > huber, huber / np.maximum(np.abs(r), 1e-9), 1.0)
            ww = np.where(ok, ww, 0.0); resid.append(np.where(ok, r, np.nan))
            ia = idx[a]; ib = idx[b]; ha = h[a]; hb = h[b]
            # term ww * (hb - ha - s)^2
            m = ok & (ib >= 0); np.add.at(diag, ib[m], ww[m]); np.add.at(rhs, ib[m], (ww * (s + np.where(ia >= 0, 0.0, ha)))[m])
            m = ok & (ia >= 0); np.add.at(diag, ia[m], ww[m]); np.add.at(rhs, ia[m], (ww * (-s + np.where(ib >= 0, 0.0, hb)))[m])
            m = ok & (ia >= 0) & (ib >= 0); rows += [ia[m], ib[m]]; cols += [ib[m], ia[m]]; vals += [-ww[m], -ww[m]]
        A = sp.coo_matrix((np.concatenate(vals + [diag + 1e-9]), (np.concatenate(rows + [np.arange(nf)]), np.concatenate(cols + [np.arange(nf)]))), shape=(nf, nf)).tocsc()
        x = spl.spsolve(A, rhs) if nf < 400000 else spl.cg(A, rhs, x0=h[free], rtol=1e-7, maxiter=4000, M=sp.diags(1.0 / (diag + 1e-9)))[0]
        d = x - h[free]; h[free] = h[free] + relax * d
        if verbose: print('   solve it %d : free %d  max|dh| %.2f  rms dh %.3f' % (it, nf, np.abs(d).max(), np.sqrt((d * d).mean())), flush=True)
        if it >= 2 and np.sqrt((d * d).mean()) < 0.03: break
    return h.astype(np.float32), resid

def candidates(st, depth=6.0):
    """interface candidates per node (criteria of grow.py, fable0358_deroule): X (H,W,K) sorted depths (nan padded), C classes (1 air->papyrus, 2 joint)."""
    D, H, W = st.shape; valid = st.max(0) > 0
    G = np.empty((D, H, W), np.float32)
    for k in range(D): G[k] = ndi.gaussian_filter(st[k].astype(np.float32), 0.8)
    T, Tair = 100.0, 92.0; Ys, Xs, Ss, Cs = [], [], [], []
    exposed = np.zeros((D, H, W), bool)
    for k in range(3, D):
        c = (G[k - 1] < T) & (G[k] >= T) & (G[k - 2] < Tair) & (G[k - 3] < Tair) & valid
        yy, xx = np.nonzero(c); fr = np.clip((T - G[k - 1][yy, xx]) / np.maximum(G[k][yy, xx] - G[k - 1][yy, xx], 1e-3), 0, 1); ss = (k - 1) + fr
        Ys.append(yy); Xs.append(xx); Ss.append(ss); Cs.append(np.ones(len(yy), np.uint8)); exposed[np.clip(np.round(ss).astype(int), 0, D - 1), yy, xx] = True
    for k in range(4, D - 5):
        left = np.max(G[k - 4:k], axis=0); right = np.max(G[k + 1:k + 5], axis=0); g0 = G[k]
        mn = (g0 < G[k - 1]) & (g0 <= G[k + 1]) & (np.minimum(left, right) - g0 >= depth) & valid & (g0 > 60)
        yy, xx = np.nonzero(mn)
        if not len(yy): continue
        lev = np.minimum(0.5 * (g0[yy, xx] + right[yy, xx]), np.maximum(T, g0[yy, xx] + 1.0)); pos = np.full(len(yy), np.nan, np.float32); prev = g0[yy, xx]
        for j in range(1, 5):
            cur = G[k + j][yy, xx]; hit = np.isnan(pos) & (cur >= lev) & (prev < lev)
            pos[hit] = (k + j - 1) + np.clip((lev[hit] - prev[hit]) / np.maximum(cur[hit] - prev[hit], 1e-3), 0, 1); prev = cur
        ok = np.isfinite(pos); kk = np.clip(np.round(pos[ok]).astype(int), 1, D - 2); dup = exposed[kk, yy[ok], xx[ok]] | exposed[kk - 1, yy[ok], xx[ok]] | exposed[kk + 1, yy[ok], xx[ok]]
        Ys.append(yy[ok][~dup]); Xs.append(xx[ok][~dup]); Ss.append(pos[ok][~dup]); Cs.append(np.full(int((~dup).sum()), 2, np.uint8))
    del exposed, G
    y = np.concatenate(Ys); x = np.concatenate(Xs); s = np.concatenate(Ss).astype(np.float32); c = np.concatenate(Cs)
    pix = y.astype(np.int64) * W + x; order = np.lexsort((s, pix)); pix = pix[order]; s = s[order]; c = c[order]
    first = np.r_[True, pix[1:] != pix[:-1]]; start = np.nonzero(first)[0]; rank = np.arange(len(pix)) - np.repeat(start, np.diff(np.r_[start, len(pix)])); K = int(rank.max()) + 1 if len(rank) else 1
    X = np.full((H * W, K), np.nan, np.float32); X[pix, rank] = s; C = np.zeros((H * W, K), np.uint8); C[pix, rank] = c
    return X.reshape(H, W, K), C.reshape(H, W, K)

def _cand_tile(args):
    a0, a1, b0, b1, ov = args; st = _R['slab']; D, H, W = st.shape; A0 = max(0, a0 - ov); A1 = min(H, a1 + ov); B0 = max(0, b0 - ov); B1 = min(W, b1 + ov)
    X, C = candidates(np.ascontiguousarray(st[:, A0:A1, B0:B1])); sl = (slice(a0 - A0, a1 - A0), slice(b0 - B0, b1 - B0))
    return a0, a1, b0, b1, X[sl], C[sl]

def candidates_par(slab, tile=256, ov=4, K=24):
    from multiprocessing import get_context
    D, H, W = slab.shape; _R['slab'] = slab
    jobs = [(a, min(H, a + tile), b, min(W, b + tile), ov) for a in range(0, H, tile) for b in range(0, W, tile)]
    X = np.full((H, W, K), np.nan, np.float32); C = np.zeros((H, W, K), np.uint8)
    with get_context('fork').Pool(min(NPROC, len(jobs))) as pool:
        for a0, a1, b0, b1, x, c in pool.imap_unordered(_cand_tile, jobs, chunksize=1):
            k = min(K, x.shape[2]); X[a0:a1, b0:b1, :k] = x[:, :, :k]; C[a0:a1, b0:b1, :k] = c[:, :, :k]
    _R.pop('slab', None); return X, C

def nearest_cand(X, C, h, cls=1):
    """nearest candidate of class `cls` (0 = any) to depth h per node: returns position (nan if none) ."""
    Xm = np.where((C == cls) if cls else (C > 0), X, np.nan); d = np.abs(Xm - h[:, :, None]); d = np.where(np.isfinite(d), d, 1e9); k = np.argmin(d, axis=2)
    v = np.take_along_axis(Xm, k[:, :, None], axis=2)[:, :, 0]; return v

def upsample(hc, shape, CS):
    """coarse (every CS nodes) -> node grid, bilinear."""
    H, W = shape; yy, xx = np.meshgrid(np.arange(H, dtype=np.float32) / CS, np.arange(W, dtype=np.float32) / CS, indexing='ij')
    return ndi.map_coordinates(hc, [yy, xx], order=1, mode='nearest')

def lock_faces(X, C, hN, r=2.5, sep=4.0, minsize=40, tol=1.0):
    """nodes where ONE air->papyrus face lies within r voxels of the predicted horizon hN and no other face (air or joint) within `sep` of it on the far side ;
    kept only in connected pieces of at least `minsize` nodes whose neighbouring nodes agree within `tol` voxels (after removing the predicted tilt)."""
    Xa = np.where(C == 1, X, np.nan); d = Xa - hN[:, :, None]; ad = np.where(np.isfinite(d), np.abs(d), 1e9); k = np.argmin(ad, axis=2)
    x1 = np.take_along_axis(Xa, k[:, :, None], axis=2)[:, :, 0]; d1 = x1 - hN
    ad2 = ad.copy(); np.put_along_axis(ad2, k[:, :, None], 1e9, axis=2); second = ad2.min(axis=2)       # distance of the next air face to the horizon
    ok = np.isfinite(x1) & (np.abs(d1) <= r) & (second >= np.abs(d1) + sep)
    # strict continuity between neighbours (relative to the horizon): remove nodes that disagree with most of their neighbours
    dd = np.where(ok, d1, np.nan); good = np.zeros_like(ok); cnt = np.zeros(ok.shape, np.int8); agree = np.zeros(ok.shape, np.int8)
    for sh in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        nb_ = np.roll(dd, sh, axis=(0, 1)); has = np.isfinite(nb_) & ok; cnt += has; agree += has & (np.abs(nb_ - dd) <= tol)
    ok &= (agree >= 2) & (agree >= cnt - 1)
    # connected pieces through agreeing neighbours
    lab, n = ndi.label(ok)
    if n:
        sz = np.bincount(lab.ravel()); ok &= sz[lab] >= minsize
    return np.where(ok, x1, np.nan).astype(np.float32)

def coarse_pins(xl, CS, minfrac=0.25):
    """locked node depths -> coarse grid: median over the CS x CS nodes of each coarse cell centred on the coarse node, where enough nodes are locked."""
    H, W = xl.shape; f = np.isfinite(xl).astype(np.float32); s = ndi.uniform_filter(np.where(f > 0, xl, 0).astype(np.float32), CS, mode='constant'); c = ndi.uniform_filter(f, CS, mode='constant')
    m = s / np.maximum(c, 1e-6); return np.where(c >= minfrac, m, np.nan)[::CS, ::CS].astype(np.float32)

def fill_residual(hN, xl, sig=6.0):
    """final node depths: locked value where locked ; elsewhere the horizon plus the locally interpolated (locked - horizon) residual."""
    f = np.isfinite(xl); r = np.where(f, xl - hN, 0).astype(np.float32); w = ndi.gaussian_filter(f.astype(np.float32), sig); rr = ndi.gaussian_filter(r, sig) / np.maximum(w, 1e-3)
    rr = np.where(w > 0.02, rr, 0); return np.where(f, xl, hN + rr).astype(np.float32)

def lock_joints(X, C, hN, r=1.5, sep=4.0, minsize=60, tol=1.0):
    """same as lock_faces for nodes under contact: ONE candidate (joint or air face) within r voxels of the horizon, no other within sep on either side."""
    Xa = np.where(C > 0, X, np.nan); d = Xa - hN[:, :, None]; ad = np.where(np.isfinite(d), np.abs(d), 1e9); k = np.argmin(ad, axis=2)
    x1 = np.take_along_axis(Xa, k[:, :, None], axis=2)[:, :, 0]; d1 = x1 - hN
    ad2 = ad.copy(); np.put_along_axis(ad2, k[:, :, None], 1e9, axis=2); second = ad2.min(axis=2)
    ok = np.isfinite(x1) & (np.abs(d1) <= r) & (second >= np.abs(d1) + sep)
    dd = np.where(ok, d1, np.nan); cnt = np.zeros(ok.shape, np.int8); agree = np.zeros(ok.shape, np.int8)
    for sh in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        nb_ = np.roll(dd, sh, axis=(0, 1)); has = np.isfinite(nb_) & ok; cnt += has; agree += has & (np.abs(nb_ - dd) <= tol)
    ok &= (agree >= 2) & (agree >= cnt - 1); lab, n = ndi.label(ok)
    if n: sz = np.bincount(lab.ravel()); ok &= sz[lab] >= minsize
    return np.where(ok, x1, np.nan).astype(np.float32)

def follow(X, C, ty, tx, E, domn, seed_h, CS=4, R=2.5, SEP=4.0, STEP=150, rounds=40, refine=2, joints=True, verbose=True, hmin=6, hmax=None, cb=None):
    """progressive horizon on a slab.  domn: node mask where the slab is valid ; seed_h: node depths known at the start (nan elsewhere).
    Each round: least-squares slope horizon in a ring of STEP px beyond what is pinned, then locking on measured air faces ; ring nodes without a
    locked face are carried by the slope horizon (hidden / contact).  Then `refine` passes: horizon re-solved from the LOCKED nodes only, locking redone.
    Returns hfin (node depths), cls (0 none, 1 seed, 2 locked air face, 3 locked joint, 4 slope horizon only), rnd (round of acquisition)."""
    H, W = domn.shape; D2 = (ty.shape[0] - 1) * 2; hmax = D2 - 6 if hmax is None else hmax
    seedn = np.isfinite(seed_h) & domn; dom = ndi.minimum_filter(domn.astype(np.uint8), 3)[::CS, ::CS] > 0; Hc, Wc = dom.shape
    xl = np.where(seedn, seed_h, np.nan).astype(np.float32); rnd_map = np.full((H, W), -1, np.int16); rnd_map[seedn] = 0
    cp = coarse_pins(xl, CS); pin = np.isfinite(cp) & dom; hpin = np.where(pin, cp, np.nan).astype(np.float32)
    lab, n = ndi.label(dom); keep = np.unique(lab[pin]); dom &= np.isin(lab, keep[keep > 0]); h = None; locked_c = pin.copy()
    for rnd in range(rounds):
        dist = ndi.distance_transform_edt(~pin) * CS * ST; idx = ndi.distance_transform_edt(~pin, return_distances=False, return_indices=True)
        act = dom & (dist <= STEP + 60)
        h0 = np.where(pin, hpin, hpin[idx[0], idx[1]]) if h is None else np.where(pin, hpin, np.where(np.isfinite(h), h, hpin[idx[0], idx[1]]))
        hs, _ = solve(ty, tx, E, h0.astype(np.float32), pin, act, CS=CS); inside = (hs >= hmin) & (hs <= hmax)
        h = np.where(act, hs, np.nan); hN = upsample(np.where(np.isfinite(h), h, h0), (H, W), CS)
        ringc = act & ~pin & (dist <= STEP) & inside; ring = ndi.zoom(ringc.astype(np.uint8), CS, order=0)[:H, :W] > 0
        x = lock_faces(X, C, hN, r=R, sep=SEP); x[~ring | ~domn] = np.nan; new = np.isfinite(x) & ~np.isfinite(xl); xl[new] = x[new]; rnd_map[new] = rnd + 1
        cp = coarse_pins(xl, CS); newpin = np.isfinite(cp) & dom & ~pin; passed = ringc & ~newpin
        hpin = np.where(newpin, cp, hpin); hpin = np.where(passed, h, hpin); pin = pin | newpin | passed; locked_c |= newpin
        if verbose: print('  round %d : ring %d coarse nodes, locked %d, carried %d ; locked area %.1f mm2' % (rnd + 1, ringc.sum(), newpin.sum(), passed.sum(), np.isfinite(xl).sum() * ST * ST * MM2), flush=True)
        if cb is not None: cb(rnd, xl)
        if ringc.sum() < 10: break
    cls = np.zeros((H, W), np.uint8); cls[np.isfinite(xl)] = 2; cls[seedn] = 1
    for p in range(refine):
        cp = coarse_pins(xl, CS); lp = np.isfinite(cp) & dom; h0 = np.where(lp, cp, np.where(pin, hpin, np.float32(D2 / 2)))
        hs, _ = solve(ty, tx, E, h0.astype(np.float32), lp, pin | lp, CS=CS); hN = fill_residual(upsample(hs, (H, W), CS), xl)
        pinn = ndi.zoom((pin | lp).astype(np.uint8), CS, order=0)[:H, :W] > 0
        x = lock_faces(X, C, hN, r=2.0, sep=SEP, minsize=20); x[~pinn | ~domn] = np.nan; new = np.isfinite(x) & ~np.isfinite(xl); xl[new] = x[new]; cls[new] = 2; rnd_map[new] = 100 + p
        if joints:
            x = lock_joints(X, C, hN, r=1.5, sep=SEP); x[~pinn | ~domn] = np.nan; new = np.isfinite(x) & ~np.isfinite(xl); xl[new] = x[new]; cls[new] = 3; rnd_map[new] = 100 + p
        if verbose: print('  refine %d : locked area %.1f mm2 (air %.1f, joint %.1f)' % (p, np.isfinite(xl).sum() * ST * ST * MM2, (cls == 2).sum() * ST * ST * MM2, (cls == 3).sum() * ST * ST * MM2), flush=True)
    cp = coarse_pins(xl, CS); lp = np.isfinite(cp) & dom; h0 = np.where(lp, cp, np.where(pin, hpin, np.float32(D2 / 2)))
    hs, _ = solve(ty, tx, E, h0.astype(np.float32), lp, pin | lp, CS=CS); hN = upsample(hs, (H, W), CS); hfin = fill_residual(hN, xl)
    pinn = ndi.zoom((pin | lp).astype(np.uint8), CS, order=0)[:H, :W] > 0; cls[(cls == 0) & pinn & domn] = 4; hfin[cls == 0] = np.nan
    return hfin, cls, rnd_map

def gap_reach(locked, seed, widths=(0, 10, 20, 40, 60, 100, 150, 200, 300)):
    """for each node of `locked`: the smallest bridge width w (px) such that the node is linked to the seed through locked nodes with gaps <= w.
    (binary dilation by w/2 nodes-equivalent, components touching the seed)."""
    out = np.full(locked.shape, 9999, np.int16)
    for w in widths[::-1]:
        r = int(round(w / (2 * ST)))
        m = ndi.binary_dilation(locked | seed, iterations=r) if r > 0 else (locked | seed)
        lab, n = ndi.label(m); keep = np.unique(lab[seed]); ok = np.isin(lab, keep[keep > 0]) & locked; out[ok] = w
    return out
