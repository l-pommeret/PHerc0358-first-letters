"""tracklib.py : follow ONE air->papyrus face from one or several seeds in a slab straightened on a reference surface (CT only: no mesh, no ink).
Dijkstra over the air->papyrus passages U[k, y, x] (depth relative to the reference surface): from an element, the 4 neighbouring columns are entered at
their passage nearest in depth, if within TOL voxels; cost of a step = 1 + (delta / 0.5)^2, so flat paths arrive first; each column keeps its first
arrival only.  Same rule as c1_track.py of fable0358_signe6, compiled (numba) so that the whole chart can be followed from many seeds."""
import numpy as np, numba as nb, heapq

@nb.njit(cache=False)
def _track(U, sy, sx, sd, tol, allow):
    K, H, W = U.shape
    h = np.full((H, W), np.nan, np.float32); cost = np.full((H, W), np.inf, np.float32); done = np.zeros((H, W), np.bool_)
    heap = [(np.float32(0.0), np.int32(0), np.int32(0), np.float32(0.0))]; heap.pop()
    for s in range(len(sy)):
        i0 = sy[s]; j0 = sx[s]; best = 1e9; bd = 0.0
        for k in range(K):
            v = U[k, i0, j0]
            if v == v and abs(v - sd[s]) < best: best = abs(v - sd[s]); bd = v
        if best < 2.5: heapq.heappush(heap, (np.float32(0.0), np.int32(i0), np.int32(j0), np.float32(bd)))
    while len(heap) > 0:
        c, i, j, d = heapq.heappop(heap)
        if done[i, j]: continue
        done[i, j] = True; h[i, j] = d; cost[i, j] = c
        for q in range(4):
            a = i + (1 if q == 0 else (-1 if q == 1 else 0)); b = j + (1 if q == 2 else (-1 if q == 3 else 0))
            if a < 0 or b < 0 or a >= H or b >= W: continue
            if done[a, b] or not allow[a, b]: continue
            best = 1e9; bd = 0.0
            for k in range(K):
                v = U[k, a, b]
                if v != v: break
                dv = abs(v - d)
                if dv < best: best = dv; bd = v
            if best <= tol:
                heapq.heappush(heap, (np.float32(c + 1.0 + (best / 0.5) ** 2), np.int32(a), np.int32(b), np.float32(bd)))
    return h, cost

def track(U, seeds, tol=0.7, allow=None):
    """U (K,H,W) float32 with nan ; seeds = list of (y, x, depth). Returns h (depth of the followed face, nan if not reached) and the arrival cost."""
    sy = np.array([s[0] for s in seeds], np.int64); sx = np.array([s[1] for s in seeds], np.int64); sd = np.array([s[2] for s in seeds], np.float64)
    if allow is None: allow = np.ones(U.shape[1:], np.bool_)
    return _track(U, sy, sx, sd, float(tol), allow)

def gap_thick(h, up, dn):
    """air above the followed face (distance to the nearest papyrus->air passage above), body thickness below (distance to the next papyrus->air passage below)."""
    ok = np.isfinite(h); hh = np.nan_to_num(h, nan=0.0)
    D = np.where(np.isfinite(dn), dn, -1e9); a = np.where(D < hh[None] - 1e-3, D, -1e9).max(0); gap = np.where(a > -1e8, hh - a, 99).astype(np.float32); gap[~ok] = np.nan
    Dp = np.where(np.isfinite(dn), dn, 1e9); b = np.where(Dp > hh[None] + 1e-3, Dp, 1e9).min(0); th = np.where(b < 1e8, b - hh, 99).astype(np.float32); th[~ok] = np.nan
    return gap, th
