"""grow.py : dip-guided follower of ONE papyrus lamella face, exposed (air above) or under contact (dark joint above). CT only, no ink information.

The surface is kept as 3-D positions P(y, x) on a chart canvas (as grow3d.py of fable0358_feuille, whose extrapolation, normals and re-charting are reused),
so the face may turn by any angle.  What is new here:
  * the interface candidates are taken on a stride-2 node grid in a slab straightened on the extrapolated surface: class 1 = air -> papyrus crossing of
    level 100 with >= 2 voxels of air before it ; class 2 = dark joint between two touching lamellae (local minimum >= `depth` grey levels deep), position =
    where the profile going into the papyrus reaches the mid level ;
  * the growth is a Dijkstra front over the nodes: a node is entered from a followed neighbour at the candidate nearest to the depth PREDICTED BY THE DIP
    OF THE CT LAYERING just under the face (structure tensor of the slab, 5 voxels under the face, smoothed 6 px), within `tol` voxels ; the deviation from
    the dip prediction is accumulated along the path with a slow decay (lam) and a path is cut when it exceeds `devmax` voxels: a face that climbs on the
    feathered edge of another lamella (a ramp) cuts the layering and is refused, a face that turns with the whole pile (a fold) is accepted ;
  * flat paths arrive first (cost 1 + (e / 0.5)^2, + penalty for a joint), each node keeps its first arrival, nothing is revised.

 init  OUT.npz  y0,y1,x0,x1  ROI [CHART.npz]   : state on the canvas window (chart coordinates of CHART, default the chart of X5b ; may exceed it)
 loop  IN.npz OUTPREFIX TAG n [half=36] [reach=160] [tol=1.0] [seam=1] [devmax=3.0]
State: P (3,H,W zyx, nan unknown), S (known), cls (0 old chart, 1 air crossing, 2 joint), it (iteration of acquisition), win, roi, sgn, n."""
import sys, os, time, subprocess, heapq
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']: os.environ[k] = '4'
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, numba as nb
from scipy import ndimage as ndi
PY = sys.executable; T0 = '/dev/shm/pommeret_fable0358_deroule'; MM2 = 9.362e-3 ** 2
SRC = os.environ.get('CHART', f'{T0}/keep/XK_meshchart.npz'); NPROC = int(os.environ.get('NPROC', '12')); ST = 2

def plane_extrap(A, S, st=4, sig=(10, 30, 90), reach=200):
    """local weighted plane fit of A over support S, evaluated everywhere up to `reach` px (cascade of scales). From grow3d.py (fable0358_feuille)."""
    a = np.where(S, A, 0).astype(np.float64)[::st, ::st]; w = S[::st, ::st].astype(np.float64); H, W = w.shape
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing='ij'); out = np.full((H, W), np.nan); dist = ndi.distance_transform_edt(~S[::st, ::st]) * st
    for s in sig[::-1]:
        s_ = s / st; G = lambda v: ndi.gaussian_filter(v, s_, mode='constant')
        m0 = G(w); mx = G(w * xx); my = G(w * yy); mxx = G(w * xx * xx); mxy = G(w * xx * yy); myy = G(w * yy * yy); mz = G(a); mxz = G(a * xx); myz = G(a * yy)
        ok = m0 > 1e-6; d0 = np.maximum(m0, 1e-12); ex = np.where(ok, mx / d0, 0); ey = np.where(ok, my / d0, 0); ez = np.where(ok, mz / d0, 0)
        cxx = mxx / d0 - ex * ex; cxy = mxy / d0 - ex * ey; cyy = myy / d0 - ey * ey; cxz = mxz / d0 - ex * ez; cyz = myz / d0 - ey * ez
        reg = (0.01 * s_) ** 2; det = (cxx + reg) * (cyy + reg) - cxy * cxy
        gx = ((cyy + reg) * cxz - cxy * cyz) / det; gy = ((cxx + reg) * cyz - cxy * cxz) / det
        est = ez + gx * (xx - ex) + gy * (yy - ey); use = ok & (m0 > 1e-4) & (dist <= min(reach, 3.0 * s)); out[use] = est[use]
    out[dist > reach] = np.nan
    full = np.repeat(np.repeat(out, st, 0), st, 1)[:A.shape[0], :A.shape[1]]
    if full.shape != A.shape: full = np.pad(full, ((0, A.shape[0] - full.shape[0]), (0, A.shape[1] - full.shape[1])), constant_values=np.nan)
    f = np.isfinite(full); full = np.where(f, ndi.gaussian_filter(np.where(f, full, 0), 3) / np.maximum(ndi.gaussian_filter(f.astype(np.float64), 3), 1e-6), np.nan); full[~f] = np.nan
    return full.astype(np.float32)

def normals(Pc, sgn):
    f = np.isfinite(Pc[0]); Pz = np.where(f, Pc, 0)
    w = ndi.gaussian_filter(f.astype(np.float32), 2); Q = np.stack([ndi.gaussian_filter(Pz[c], 2) / np.maximum(w, 1e-6) for c in range(3)])
    dy = np.stack([np.gradient(Q[c], axis=0) for c in range(3)]); dx = np.stack([np.gradient(Q[c], axis=1) for c in range(3)])
    n = np.cross(dy, dx, axis=0); n /= np.linalg.norm(n, axis=0, keepdims=True) + 1e-9; n *= sgn
    bad = ~ndi.binary_erosion(f, iterations=3)
    if bad.any() and (~bad & f).any():
        idx = ndi.distance_transform_edt(bad | ~f, return_distances=False, return_indices=True); n = n[:, idx[0], idx[1]]
    return n.astype(np.float32)

_R = {}
def _job(rc):
    import ct
    r, c, B = rc; Pb = _R['P'][:, r:r + B:ST, c:c + B:ST]; Nb = _R['N'][:, r:r + B:ST, c:c + B:ST]; m = _R['band'][r:r + B:ST, c:c + B:ST]; half = _R['half']; D = 2 * half + 1
    res = np.zeros((D,) + m.shape, np.uint8)
    if not m.any(): return r, c, res
    p = Pb[:, m]; n = Nb[:, m]; ends = np.concatenate([p + half * n, p - half * n], axis=1); lo = np.maximum(np.floor(ends.min(1)).astype(int) - 3, 0); hi = np.ceil(ends.max(1)).astype(int) + 4
    if np.prod((hi - lo).astype(np.float64)) > 3e9: return r, c, res
    vol = ct.load(lo, hi, quiet=True); q0 = p - lo[:, None].astype(np.float32)
    for k in range(D):
        res[k][m] = np.clip(ndi.map_coordinates(vol, q0 - (k - half) * n, order=1, mode='constant', cval=0, prefilter=False, output=np.float32) + .5, 0, 255).astype(np.uint8)
    return r, c, res

def render(Pc, N, band, half, B=256):
    """slab of 2*half+1 planes around Pc on the stride-ST node grid of the bounding box of `band` (index increasing into the papyrus = towards -N)."""
    from multiprocessing import get_context
    ys, xs = np.nonzero(band); r0 = ys.min() - ys.min() % B; q0 = xs.min() - xs.min() % B; r1 = ys.max() + 1; q1 = xs.max() + 1
    r1 = min(band.shape[0], r0 + -(-(r1 - r0) // B) * B); q1 = min(band.shape[1], q0 + -(-(q1 - q0) // B) * B)
    Hs = (r1 - r0 + ST - 1) // ST; Ws = (q1 - q0 + ST - 1) // ST; D = 2 * half + 1; st = np.zeros((D, Hs, Ws), np.uint8)
    _R.update(P=Pc, N=N, band=band, half=half)
    jobs = [(r, c, B) for r in range(r0, r1, B) for c in range(q0, q1, B) if band[r:r + B, c:c + B].any()]
    with get_context('fork').Pool(NPROC) as pool:
        for r, c, res in pool.imap_unordered(_job, jobs, chunksize=1):
            a = (r - r0) // ST; b = (c - q0) // ST; st[:, a:a + res.shape[1], b:b + res.shape[2]] = res
    return st, (r0, r1, q0, q1)

def candidates(st, depth=6.0):
    """interface candidates per node: returns X (Hs,Ws,K) sorted depths (nan padded), C classes, and the smoothed slab G (float32)."""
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
    del exposed
    y = np.concatenate(Ys); x = np.concatenate(Xs); s = np.concatenate(Ss).astype(np.float32); c = np.concatenate(Cs)
    pix = y.astype(np.int64) * W + x; order = np.lexsort((s, pix)); pix = pix[order]; s = s[order]; c = c[order]
    first = np.r_[True, pix[1:] != pix[:-1]]; start = np.nonzero(first)[0]; rank = np.arange(len(pix)) - np.repeat(start, np.diff(np.r_[start, len(pix)])); K = int(rank.max()) + 1 if len(rank) else 1
    X = np.full((H * W, K), np.nan, np.float32); X[pix, rank] = s; C = np.zeros((H * W, K), np.uint8); C[pix, rank] = c
    return X.reshape(H, W, K), C.reshape(H, W, K), G

def dip(G, chunk=320, ov=16):
    """slopes of the CT layering in slab coordinates: depth index per node step along y and x (structure tensor, smoothed 2 voxels in depth, 3 nodes laterally).
    Computed by bands of rows to bound the memory."""
    D, H, W = G.shape; hy = np.empty((D, H, W), np.int16); hx = np.empty((D, H, W), np.int16); sm = lambda a: ndi.gaussian_filter(a, (2.0, 3.0, 3.0))
    q = lambda t, bad: np.where(bad, -32768, np.clip(np.round(t * 1000), -32000, 32000)).astype(np.int16)
    for y0 in range(0, H, chunk):
        a = max(0, y0 - ov); b = min(H, y0 + chunk + ov); G3 = ndi.gaussian_filter1d(G[:, a:b], 1.0, axis=0)
        gk = np.gradient(G3, axis=0); gy = np.gradient(G3, axis=1); gx = np.gradient(G3, axis=2); del G3
        Jkk = sm(gk * gk); Jky = sm(gk * gy); Jkx = sm(gk * gx); del gk, gy, gx
        ty = -Jky / np.maximum(Jkk, 1e-3); tx = -Jkx / np.maximum(Jkk, 1e-3); bad = Jkk < 2.0; ty = q(ty, bad); tx = q(tx, bad)
        e = min(H, y0 + chunk); hy[:, y0:e] = ty[:, y0 - a:e - a]; hx[:, y0:e] = tx[:, y0 - a:e - a]; del Jkk, Jky, Jkx, ty, tx
    return hy, hx

_T = {}
def _tile(args):
    a0, a1, b0, b1, ov = args; st = _T['st']; D, H, W = st.shape; A0 = max(0, a0 - ov); A1 = min(H, a1 + ov); B0 = max(0, b0 - ov); B1 = min(W, b1 + ov)
    X, C, G = candidates(np.ascontiguousarray(st[:, A0:A1, B0:B1])); hy, hx = dip(G); sl = (slice(a0 - A0, a1 - A0), slice(b0 - B0, b1 - B0))
    return a0, a1, b0, b1, X[sl], C[sl], hy[(slice(None),) + sl], hx[(slice(None),) + sl]

def cand_dip_tiles(st, bandn, tile=192, ov=16):
    """candidates and dip computed only on the tiles of the node grid that contain nodes of the band, in parallel."""
    from multiprocessing import get_context
    D, H, W = st.shape; _T['st'] = st
    jobs = [(a, min(H, a + tile), b, min(W, b + tile), ov) for a in range(0, H, tile) for b in range(0, W, tile) if bandn[a:a + tile, b:b + tile].any()]
    res = []
    with get_context('fork').Pool(min(NPROC, max(1, len(jobs)))) as pool:
        for r in pool.imap_unordered(_tile, jobs, chunksize=1): res.append(r)
    K = max([r[4].shape[2] for r in res] + [1]); X = np.full((H, W, K), np.nan, np.float32); C = np.zeros((H, W, K), np.uint8)
    hy = np.full((D, H, W), -32768, np.int16); hx = np.full((D, H, W), -32768, np.int16)
    for a0, a1, b0, b1, x, c, ty, tx in res:
        X[a0:a1, b0:b1, :x.shape[2]] = x; C[a0:a1, b0:b1, :c.shape[2]] = c; hy[:, a0:a1, b0:b1] = ty; hx[:, a0:a1, b0:b1] = tx
    _T.clear(); return X, C, hy, hx

@nb.njit(cache=False)
def _front(X, C, h0, allow, hy, hx, tol, tolabs, lam, devmax, seampen, use_seam, below, maxrun):
    H, W, K = X.shape; D = hy.shape[0]
    h = h0.copy(); cls = np.zeros((H, W), np.uint8); dev = np.zeros((H, W), np.float32); done = np.zeros((H, W), np.bool_); nodip = np.zeros((H, W), np.bool_)
    heap = [(np.float32(0.0), np.int32(0), np.int32(0), np.float32(0.0), np.float32(0.0), np.int32(0), np.int32(0), np.int32(0))]; heap.pop()
    for i in range(H):
        for j in range(W):
            if h0[i, j] == h0[i, j]:
                done[i, j] = True; fr = False
                for q in range(4):
                    a = i + (1 if q == 0 else (-1 if q == 1 else 0)); b = j + (1 if q == 2 else (-1 if q == 3 else 0))
                    if a >= 0 and b >= 0 and a < H and b < W and allow[a, b] and not (h0[a, b] == h0[a, b]): fr = True
                if fr: heapq.heappush(heap, (np.float32(0.0), np.int32(i), np.int32(j), np.float32(h0[i, j]), np.float32(0.0), np.int32(0), np.int32(-1), np.int32(0)))
    n = 0
    while len(heap) > 0:
        c, i, j, d, dv, cl, fl, run = heapq.heappop(heap)
        if fl >= 0:
            if done[i, j]: continue
            done[i, j] = True; h[i, j] = d; cls[i, j] = cl; dev[i, j] = dv; nodip[i, j] = fl == 1; n += 1
        kd = int(d + below + 0.5)
        if kd < 0: kd = 0
        if kd > D - 1: kd = D - 1
        for q in range(4):
            a = i + (1 if q == 0 else (-1 if q == 1 else 0)); b = j + (1 if q == 2 else (-1 if q == 3 else 0))
            if a < 0 or b < 0 or a >= H or b >= W: continue
            if done[a, b] or not allow[a, b]: continue
            if q < 2: r1 = hy[kd, i, j]; r2 = hy[kd, a, b]; sg = 1.0 if q == 0 else -1.0
            else: r1 = hx[kd, i, j]; r2 = hx[kd, a, b]; sg = 1.0 if q == 2 else -1.0
            s1 = np.nan if r1 == -32768 else r1 * 0.001; s2 = np.nan if r2 == -32768 else r2 * 0.001
            nd = 0
            if s1 == s1 and s2 == s2: sl = 0.5 * (s1 + s2)
            elif s1 == s1: sl = s1
            elif s2 == s2: sl = s2
            else: sl = 0.0; nd = 1
            pred = d + sg * sl; best = 1e9; bv = 0.0; bc = 0
            for k in range(K):
                v = X[a, b, k]
                if v != v: break
                if C[a, b, k] == 2 and not use_seam: continue
                e = abs(v - pred)
                if e < best: best = e; bv = v; bc = C[a, b, k]
            if best <= tol and abs(bv - d) <= tolabs:
                ndv = lam * dv + (bv - pred); nrun = run + 1 if bc == 2 else 0
                if abs(ndv) <= devmax and nrun <= maxrun:
                    heapq.heappush(heap, (np.float32(c + 1.0 + (best / 0.5) ** 2 + (seampen if bc == 2 else 0.0) + (1.0 if nd == 1 else 0.0)), np.int32(a), np.int32(b), np.float32(bv), np.float32(ndv), np.int32(bc), np.int32(nd), np.int32(nrun)))
    return h, cls, dev, nodip, n

def iteration(s, tag, half, reach, tol, seam, devmax):
    P = s['P']; S = s['S']; roi = s['roi']; sgn = float(s['sgn']); H, W = S.shape; t0 = time.time(); n_it = int(s['n'])
    mean = np.nanmean(P[:, S], axis=1).astype(np.float32)
    Pc = np.stack([plane_extrap(P[c] - mean[c], S, reach=reach) + mean[c] for c in range(3)])
    f = np.isfinite(Pc[0]); new = f & roi & ~S
    if n_it >= 2:
        recent = S & (s['it'] >= n_it - 1) & (s['it'] > 0)
        if recent.any(): new &= ndi.distance_transform_edt(~recent) <= reach + 60
        else: new &= False
    if new.sum() < 50: return None
    band = f & (ndi.distance_transform_edt(~new) <= 40) & (roi | S)
    N = normals(Pc, sgn); t1 = time.time()
    st, (r0, r1, q0, q1) = render(Pc, N, band, half); D, Hs, Ws = st.shape; t2 = time.time()
    X, C, hy, hx = cand_dip_tiles(st, band[r0:r0 + Hs * ST:ST, q0:q0 + Ws * ST:ST]); del st; t3 = time.time()
    sl = (slice(r0, r0 + Hs * ST, ST), slice(q0, q0 + Ws * ST, ST))
    def node(a, fill):
        o = np.full((Hs, Ws), fill, a.dtype); v = a[sl]; o[:v.shape[0], :v.shape[1]] = v; return o
    Sn = node(S, False); bn = node(band, False); rn = node(roi, False)
    Pcn = np.stack([node(Pc[c], np.float32(np.nan)) for c in range(3)]); Nn = np.stack([node(N[c], np.float32(0)) for c in range(3)]); Pn = np.stack([node(P[c], np.float32(np.nan)) for c in range(3)])
    h0 = np.full((Hs, Ws), np.nan, np.float32); h0[Sn] = half + np.sum((Pcn - Pn) * Nn, axis=0)[Sn]; h0[~bn] = np.nan; h0[(h0 < 1) | (h0 > D - 2)] = np.nan
    allow = bn & rn & ~Sn
    h, cls, dev, nodip, n = _front(X, C, h0, allow, hy, hx, tol, 3.0, 0.95, devmax, 3.0, bool(seam), 5.0, int(os.environ.get('MAXRUN', '20')))
    newn = np.isfinite(h) & ~np.isfinite(h0); t4 = time.time()
    # back to the full-resolution canvas: bilinear interpolation of the node depths where the 4 surrounding nodes are followed
    known = np.isfinite(h); idx = ndi.distance_transform_edt(~known, return_distances=False, return_indices=True); hf = h[idx[0], idx[1]]
    Hb, Wb = min(H - r0, Hs * ST), min(W - q0, Ws * ST); yy, xx = np.meshgrid(np.arange(Hb, dtype=np.float32) / ST, np.arange(Wb, dtype=np.float32) / ST, indexing='ij')
    hup = ndi.map_coordinates(hf, [yy, xx], order=1, mode='nearest'); kup = ndi.map_coordinates(known.astype(np.float32), [yy, xx], order=1, mode='nearest') > 0.999
    nup = ndi.map_coordinates(newn.astype(np.float32), [yy, xx], order=1, mode='nearest') > 0.01; cup = cls[np.clip(np.round(yy).astype(int), 0, Hs - 1), np.clip(np.round(xx).astype(int), 0, Ws - 1)]
    fs = (slice(r0, r0 + Hb), slice(q0, q0 + Wb)); take = kup & nup & ~S[fs] & roi[fs] & band[fs]
    Pnew = Pc[(slice(None),) + fs] - (hup - half)[None] * N[(slice(None),) + fs]
    yn, xn = np.nonzero(take); P[:, yn + r0, xn + q0] = Pnew[:, yn, xn]; S[yn + r0, xn + q0] = True; s['cls'][yn + r0, xn + q0] = np.maximum(cup[yn, xn], 1); s['it'][yn + r0, xn + q0] = n_it + 1; s['n'] = n_it + 1
    air = int((cup[yn, xn] != 2).sum()); sm = int((cup[yn, xn] == 2).sum())
    print('ITER %s it %d : +%.2f mm2 (air %.2f, joint %.2f ; nodes %d, no-dip %d) ; total %.2f mm2 ; band %.1f mm2 ; %.0fs (extrap %.0f render %.0f cand+dip %.0f front %.0f)' % (tag, n_it + 1, len(yn) * MM2, air * MM2, sm * MM2, n, int(nodip.sum()), S.sum() * MM2, band.sum() * MM2, time.time() - t0, t1 - t0, t2 - t1, t3 - t2, t4 - t3), flush=True)
    return len(yn) * MM2

def save(s, out): np.savez(out, **s)

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'init':
        out = sys.argv[2]; y0, y1, x0, x1 = map(int, sys.argv[3].split(',')); g = np.load(sys.argv[5] if len(sys.argv) > 5 else SRC); P0 = g['P']; V0 = g['valid']; N0 = g['N']
        H, W = y1 - y0, x1 - x0; P = np.full((3, H, W), np.nan, np.float32); S = np.zeros((H, W), bool)
        ya, yb = max(y0, 0), min(y1, V0.shape[0]); xa, xb = max(x0, 0), min(x1, V0.shape[1])
        S[ya - y0:yb - y0, xa - x0:xb - x0] = V0[ya:yb, xa:xb]; P[:, ya - y0:yb - y0, xa - x0:xb - x0] = P0[:, ya:yb, xa:xb]; P[:, ~S] = np.nan
        yy, xx = np.meshgrid(np.arange(y0, y1), np.arange(x0, x1), indexing='ij'); roi = eval(sys.argv[4]); roi = np.broadcast_to(roi, (H, W)).copy()
        if os.environ.get('SEED'):      # validation runs: keep only a part of the chart as known
            S &= np.broadcast_to(eval(os.environ['SEED']), (H, W)); P[:, ~S] = np.nan
        Nn = np.zeros((3, H, W), np.float32); Nn[:, ya - y0:yb - y0, xa - x0:xb - x0] = N0[:, ya:yb, xa:xb].astype(np.float32)
        Si = ndi.binary_erosion(S, iterations=8); Pz = np.where(S, P, 0)
        dy = np.stack([np.gradient(Pz[c], axis=0) for c in range(3)]); dx = np.stack([np.gradient(Pz[c], axis=1) for c in range(3)]); n = np.cross(dy, dx, axis=0)
        sgn = float(np.sign(np.median(np.sum(n * Nn, axis=0)[Si])))
        save(dict(P=P, S=S, cls=np.zeros((H, W), np.uint8), it=np.zeros((H, W), np.int16), win=np.array([y0, y1, x0, x1]), roi=roi, sgn=sgn, n=0), out)
        print('init', (H, W), 'known mm2 %.1f' % (S.sum() * MM2), 'roi mm2 %.1f' % (roi.sum() * MM2), 'sgn', sgn)
    elif mode == 'loop':
        s = dict(np.load(sys.argv[2])); pref = sys.argv[3]; tag = sys.argv[4]; n = int(sys.argv[5]); half = int(sys.argv[6]) if len(sys.argv) > 6 else 36
        reach = int(sys.argv[7]) if len(sys.argv) > 7 else 160; tol = float(sys.argv[8]) if len(sys.argv) > 8 else 1.0; seam = int(sys.argv[9]) if len(sys.argv) > 9 else 1
        devmax = float(sys.argv[10]) if len(sys.argv) > 10 else 3.0
        small = 0; RELAX = int(os.environ.get('RELAX', '2')); dirty = False
        def relax(s):
            save(s, f'{pref}_pre.npz')
            o = subprocess.run([PY, f'{HERE}/relax.py', f'{pref}_pre.npz', f'{pref}_last.npz', '6', '60'], capture_output=True, text=True); print('   relax:', o.stdout.strip().split('\n')[-1], o.stderr[-300:], flush=True)
            r = dict(np.load(f'{pref}_last.npz')); r.pop('srcy', None); r.pop('srcx', None); return r
        for i in range(n):
            got = iteration(s, tag, half, reach, tol, seam, devmax)
            if got is None: print('nothing left to try'); break
            dirty = True
            if RELAX and (i + 1) % RELAX == 0: s = relax(s); dirty = False
            else: save(s, f'{pref}_last.npz')
            small = small + 1 if got < 0.3 else 0
            if small >= 2: print('growth exhausted'); break
        if dirty and RELAX: s = relax(s)
        print('LOOP_DONE', tag, 'iterations', int(s['n']), 'total mm2 %.2f' % (s['S'].sum() * MM2), 'new mm2 %.2f' % ((s['S'] & (s['it'] > 0)).sum() * MM2), flush=True)
