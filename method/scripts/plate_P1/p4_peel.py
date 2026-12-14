"""p4_peel.py : seeded growth of single faces a(b, c) (air on the +a side) from the crossings of p3_faces.py, linear prediction,
tight tolerance. Seeds given as name:c,b,a ; output keep/peel_<name>.npy (a over the (c, b) grid, NaN where not acquired)."""
import sys, numpy as np, numba
sys.dont_write_bytecode = True
D = '/dev/shm/pommeret_fable0358_plaque/'
g = np.load(D + 'faces_a_tol1.5.npz'); cr = g['cr']; cnt = g['cnt']; bl, bh, cl, ch, al, ah = g['box']
@numba.njit(cache=True)
def grow(cr, cnt, si, sj, sa, tol, maxn):
    nc, nb, K = cr.shape; A = np.full((nc, nb), np.nan, np.float32); order = np.zeros((nc, nb), np.int32)
    # seed: nearest crossing
    best = -1; bd = 1e9
    for k in range(cnt[si, sj]):
        d = abs(cr[si, sj, k] - sa)
        if d < bd: bd = d; best = k
    if best < 0 or bd > 3: return A, order
    A[si, sj] = cr[si, sj, best]; qi = np.zeros(nc * nb, np.int32); qj = np.zeros(nc * nb, np.int32); qi[0] = si; qj[0] = sj; h = 0; t = 1; order[si, sj] = 1
    inq = np.zeros((nc, nb), np.uint8); inq[si, sj] = 1
    while h < t and t < maxn:
        i = qi[h]; j = qj[h]; h += 1
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ii = i + di; jj = j + dj
            if ii < 0 or jj < 0 or ii >= nc or jj >= nb or inq[ii, jj]: continue
            # prediction from all acquired neighbours of (ii, jj)
            s = 0.0; n = 0
            for ei, ej in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                pi = ii + ei; pj = jj + ej
                if pi < 0 or pj < 0 or pi >= nc or pj >= nb or np.isnan(A[pi, pj]): continue
                p2i = pi + ei; p2j = pj + ej
                if 0 <= p2i < nc and 0 <= p2j < nb and not np.isnan(A[p2i, p2j]): s += 2 * A[pi, pj] - A[p2i, p2j]
                else: s += A[pi, pj]
                n += 1
            if n == 0: continue
            pred = s / n; best = -1; bd = 1e9
            for k in range(cnt[ii, jj]):
                d = abs(cr[ii, jj, k] - pred)
                if d < bd: bd = d; best = k
            if best >= 0 and bd <= tol:
                A[ii, jj] = cr[ii, jj, best]; inq[ii, jj] = 1; qi[t] = ii; qj[t] = jj; t += 1; order[ii, jj] = t
    return A, order
tol = 1.0
for s in sys.argv[1:]:
    nm, v = s.split(':'); c0, b0, a0 = [float(x) for x in v.split(',')]
    A, order = grow(cr, cnt, int(round(c0 - cl)), int(round(b0 - bl)), a0, tol, cr.shape[0] * cr.shape[1])
    print(nm, 'acquired', np.isfinite(A).sum(), 'mm2 nominal %.2f' % (np.isfinite(A).sum() * 8.7648e-5))
    np.save(D + 'peel_%s.npy' % nm, A); np.save(D + 'peel_%s_order.npy' % nm, order)
