"""union.py PATCHES.npz OUT_geom.npz [flank_step=8] [bridge_step=4] : ONE parametrisation of W5 + hinge strip + flank.
W5 keeps its own flattened chart coordinates (they become the frame). The nodes of the flank and of the hinge strip are placed in that frame by
a least-squares conformal map (LSCM) followed by as-rigid-as-possible (ARAP) iterations on their true 3-D triangles, tied to W5 (and to each other)
at the points that coincide in 3-D (< 1.5 voxel). No ink information. Output: 1 px/voxel position field Q (zyx) over the joined chart, valid, src
(1 = W5, 2 = flank, 3 = hinge strip), measured (interface measured in the source patch), W5 offset. This chart is the source grid of the final
flatboi/SLIM flattening (the whole joined mesh is flattened once more, all together)."""
import sys, os, numpy as np, cv2, time
sys.dont_write_bytecode = True
from scipy import ndimage as ndi, sparse as sp
from scipy.sparse.linalg import factorized
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.interpolate import LinearNDInterpolator
PO = '/workdir/pommeret/ink0306/prix_out/'
p = np.load(sys.argv[1]); out = sys.argv[2]; stf = int(sys.argv[3]) if len(sys.argv) > 3 else 8; stb = int(sys.argv[4]) if len(sys.argv) > 4 else 4
Q5 = p['Q5']; V5 = p['V5']; S5 = p['S5']; Qf = p['Qf']; Vf = p['Vf']; Sf = p['Sf']; Qb = p['Qb']; Vb = p['Vb']; Kb = p['Kb']
W2dom = np.load(PO + 'fable0358_gauche/keep/Wv2_geom.npz')['valid']; t0 = time.time()
def grid_mesh(Q, V, st):
    """nodes on the stride grid, triangles from quads whose 4 corners are valid. Returns node index map, xyz (n,3), tris (m,3)."""
    v = V[::st, ::st]; q = Q[:, ::st, ::st]; idx = -np.ones(v.shape, np.int64); idx[v] = np.arange(v.sum())
    a = idx[:-1, :-1]; b = idx[:-1, 1:]; c = idx[1:, :-1]; d = idx[1:, 1:]; ok = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    tris = np.concatenate([np.stack([a[ok], b[ok], c[ok]], 1), np.stack([b[ok], d[ok], c[ok]], 1)])
    return idx, q[:, v].T.astype(np.float64), tris
idf, Xf, Tf = grid_mesh(Qf, Vf, stf); idb, Xb, Tb = grid_mesh(Qb, Vb, stb); nf, nb = len(Xf), len(Xb)
X = np.concatenate([Xf, Xb]); T = np.concatenate([Tf, Tb + nf]); N = nf + nb
# keep the connected component(s) that will carry ties: largest component of each patch
def main_comp(Tr, n):
    A = sp.coo_matrix((np.ones(len(Tr) * 3), (np.r_[Tr[:, 0], Tr[:, 1], Tr[:, 2]], np.r_[Tr[:, 1], Tr[:, 2], Tr[:, 0]])), shape=(n, n)); nc, lab = connected_components(A, directed=False)
    used = np.zeros(n, bool); used[Tr.ravel()] = True; cnt = np.bincount(lab[used], minlength=nc); return lab == cnt.argmax()
keepn = np.r_[main_comp(Tf, nf), main_comp(Tb, nb)]; T = T[keepn[T].all(1)]
print('nodes flank %d bridge %d ; triangles %d ; kept nodes %d' % (nf, nb, len(T), keepn.sum()))
# ---- local isometric frames of the triangles
P1, P2, P3 = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]; e12 = P2 - P1; e13 = P3 - P1; L = np.linalg.norm(e12, axis=1); ex = e12 / L[:, None]
x3 = (e13 * ex).sum(1); y3 = np.linalg.norm(e13 - x3[:, None] * ex, axis=1); area = 0.5 * L * y3; good = (area > 1e-3) & np.isfinite(area); T = T[good]; L = L[good]; x3 = x3[good]; y3 = y3[good]; area = area[good]
xs = np.stack([np.zeros_like(L), L, x3], 1); ys = np.stack([np.zeros_like(L), np.zeros_like(L), y3], 1); nt = len(T)
Wc = np.stack([ys[:, 1] - ys[:, 2], ys[:, 2] - ys[:, 0], ys[:, 0] - ys[:, 1]], 1) / (2 * area[:, None]); Zc = np.stack([xs[:, 2] - xs[:, 1], xs[:, 0] - xs[:, 2], xs[:, 1] - xs[:, 0]], 1) / (2 * area[:, None])
ri = np.repeat(np.arange(nt), 3); Dx = sp.csr_matrix((Wc.ravel(), (ri, T.ravel())), shape=(nt, N)); Dy = sp.csr_matrix((Zc.ravel(), (ri, T.ravel())), shape=(nt, N))
# ---- ties
ys5, xs5 = np.nonzero((V5 & W2dom)[::2, ::2]); tree5 = cKDTree(Q5[:, ::2, ::2][:, ys5, xs5].T); d5, j5 = tree5.query(X, distance_upper_bound=1.5); t5 = np.isfinite(d5) & keepn
rows = []; cols = []; vals = []; dx = []; dy = []; k = 0
for i in np.nonzero(t5)[0]:
    rows.append(k); cols.append(i); vals.append(1.0); dx.append(xs5[j5[i]] * 2.0); dy.append(ys5[j5[i]] * 2.0); k += 1
n_w5 = k
# bridge nodes <-> flank grid (bilinear on 4 flank nodes)
yf, xf = np.nonzero(Vf[::2, ::2]); treef = cKDTree(Qf[:, ::2, ::2][:, yf, xf].T); dfb, jfb = treef.query(Xb, distance_upper_bound=1.5)
for ib in np.nonzero(np.isfinite(dfb))[0]:
    if not keepn[nf + ib]: continue
    r = yf[jfb[ib]] * 2.0 / stf; c = xf[jfb[ib]] * 2.0 / stf; r0 = int(np.floor(r)); c0 = int(np.floor(c)); fr = r - r0; fc = c - c0
    if r0 + 1 >= idf.shape[0] or c0 + 1 >= idf.shape[1]: continue
    nn = [idf[r0, c0], idf[r0, c0 + 1], idf[r0 + 1, c0], idf[r0 + 1, c0 + 1]]; ww = [(1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc]
    if min(nn) < 0 or not keepn[nn].all(): continue
    rows += [k] * 5; cols += [nf + ib] + nn; vals += [1.0] + [-w for w in ww]; dx.append(0.0); dy.append(0.0); k += 1
C = sp.csr_matrix((vals, (rows, cols)), shape=(k, N)); dx = np.array(dx); dy = np.array(dy)
print('ties: to W5 %d (flank %d, bridge %d) ; bridge-flank %d' % (n_w5, int(t5[:nf].sum()), int(t5[nf:].sum()), k - n_w5))
lam = 60.0; sA = sp.diags(area)
# ---- LSCM (orientation-preserving conformal), z = [u ; v]
sq = sp.diags(np.sqrt(area)); M = sp.vstack([sp.hstack([sq @ Dx, -(sq @ Dy)]), sp.hstack([sq @ Dy, sq @ Dx])]).tocsr(); Z0 = sp.csr_matrix((k, N))
Cz = sp.vstack([sp.hstack([C, Z0]), sp.hstack([Z0, C])]).tocsr(); dz = np.r_[dx, dy]
free = np.r_[keepn, keepn]; Mk = M[:, free]; Ck = Cz[:, free]; H = (Mk.T @ Mk + lam * (Ck.T @ Ck) + 1e-8 * sp.eye(free.sum())).tocsc(); z = np.zeros(2 * N); z[free] = factorized(H)(lam * (Ck.T @ dz))
u = z[:N].copy(); v = z[N:].copy(); print('LSCM done %.0fs' % (time.time() - t0))
def report(tag):
    j11 = Dx @ u; j12 = Dy @ u; j21 = Dx @ v; j22 = Dy @ v; det = j11 * j22 - j12 * j21; fro = np.sqrt(j11 ** 2 + j12 ** 2 + j21 ** 2 + j22 ** 2)
    s1 = np.sqrt(np.maximum((fro ** 2 + np.sqrt(np.maximum(fro ** 4 - 4 * det ** 2, 0))) / 2, 0)); s2 = np.abs(det) / np.maximum(s1, 1e-9); res = np.hypot(C @ u - dx, C @ v - dy)
    print('%s: flipped %.4f ; singular values pct 1/5/50/95/99 : max %s min %s ; tie residual px median %.2f p90 %.2f p99 %.2f (W5 ties: %.2f / %.2f)' % (
        tag, float((det <= 0).mean()), np.percentile(s1, [1, 5, 50, 95, 99]).round(3), np.percentile(s2, [1, 5, 50, 95, 99]).round(3), np.median(res), np.percentile(res, 90), np.percentile(res, 99), np.median(res[:n_w5]), np.percentile(res[:n_w5], 90)))
    return det
report('LSCM')
# ---- ARAP local / global
Ck1 = C[:, keepn]; Dxk = Dx[:, keepn]; Dyk = Dy[:, keepn]; Lm = (Dxk.T @ sA @ Dxk + Dyk.T @ sA @ Dyk + lam * (Ck1.T @ Ck1) + 1e-8 * sp.eye(keepn.sum())).tocsc(); solve = factorized(Lm)
for it in range(60):
    j11 = Dx @ u; j12 = Dy @ u; j21 = Dx @ v; j22 = Dy @ v; th = np.arctan2(j21 - j12, j11 + j22); cth, sth = np.cos(th), np.sin(th)
    u[keepn] = solve(Dxk.T @ (area * cth) + Dyk.T @ (area * -sth) + lam * (Ck1.T @ dx)); v[keepn] = solve(Dxk.T @ (area * sth) + Dyk.T @ (area * cth) + lam * (Ck1.T @ dy))
    if it in (0, 9, 29, 59): report('ARAP it %d' % (it + 1))
# ---- raster: joined chart in the W5 frame
H5, W5w = V5.shape; uu = u[keepn]; vv = v[keepn]; x0 = int(np.floor(min(0, uu.min() - 8))); y0 = int(np.floor(min(0, vv.min() - 8))); x1 = int(np.ceil(max(W5w, uu.max() + 8))); y1 = int(np.ceil(max(H5, vv.max() + 8)))
Hc, Wcv = y1 - y0, x1 - x0; print('canvas', Hc, Wcv, 'W5 origin at (y, x)', -y0, -x0)
def raster(idx, off, n, st, Qd, Vd, extra):
    """inverse map canvas pixel -> patch grid coordinates (linear inside the flattened triangles of the patch), then dense 3-D positions."""
    rr, cc = np.nonzero(idx >= 0); nid = idx[rr, cc] + off; ok = keepn[nid]; rr, cc, nid = rr[ok], cc[ok], nid[ok]; pu = u[nid] - x0; pv = v[nid] - y0
    Tp = T[(T >= off).all(1) & (T < off + n).all(1)]; mask = np.zeros((Hc, Wcv), np.uint8)
    pts = np.round(np.stack([u[Tp] - x0, v[Tp] - y0], -1) * 16).astype(np.int32); cv2.fillPoly(mask, list(pts), 1, shift=4)
    bx0, bx1 = int(max(0, pu.min() - 2)), int(min(Wcv, pu.max() + 3)); by0, by1 = int(max(0, pv.min() - 2)), int(min(Hc, pv.max() + 3))
    interp = LinearNDInterpolator(np.stack([pu, pv], 1), np.stack([rr * float(st), cc * float(st)], 1)); gy, gx = np.nonzero(mask[by0:by1, bx0:bx1]); g = interp(np.stack([gx + bx0, gy + by0], 1).astype(np.float64))
    okg = np.isfinite(g).all(1); gy, gx, g = gy[okg] + by0, gx[okg] + bx0, g[okg]
    Pp = np.stack([ndi.map_coordinates(Qd[i], [g[:, 0], g[:, 1]], order=1, mode='nearest') for i in range(3)]); vd = ndi.map_coordinates(Vd.astype(np.float32), [g[:, 0], g[:, 1]], order=1, mode='nearest') > 0.99
    ex = [ndi.map_coordinates(e.astype(np.float32), [g[:, 0], g[:, 1]], order=0, mode='nearest') for e in extra]
    return gy[vd], gx[vd], Pp[:, vd], [e[vd] for e in ex], g[vd]
Q = np.zeros((3, Hc, Wcv), np.float32); valid = np.zeros((Hc, Wcv), bool); src = np.zeros((Hc, Wcv), np.uint8); meas = np.zeros((Hc, Wcv), bool); pgr = np.full((2, Hc, Wcv), np.nan, np.float32)
# lowest priority first: W5 valid, then bridge, then flank, then W5 measured
sl5 = (slice(-y0, -y0 + H5), slice(-x0, -x0 + W5w))
for i in range(3): Q[i][sl5] = np.where(V5, Q5[i], 0)
valid[sl5] = V5; src[sl5][V5] = 1; meas[sl5] = S5
gy, gx, Pp, ex, g = raster(idb, nf, nb, stb, Qb, Vb, [Kb]); Q[:, gy, gx] = Pp; valid[gy, gx] = True; src[gy, gx] = 3; meas[gy, gx] = False; kb = np.zeros((Hc, Wcv), np.uint8); kb[gy, gx] = ex[0].astype(np.uint8)
gy, gx, Pp, ex, g = raster(idf, 0, nf, stf, Qf, Vf, [Sf]); Q[:, gy, gx] = Pp; valid[gy, gx] = True; src[gy, gx] = 2; meas[gy, gx] = ex[0] > 0.5; pgr[:, gy, gx] = g.T
m5 = np.zeros((Hc, Wcv), bool); m5[sl5] = ndi.binary_closing(S5, iterations=12) & V5
for i in range(3): Q[i][sl5] = np.where(m5[sl5], Q5[i], Q[i][sl5])
src[m5] = 1; meas[sl5] = np.where(m5[sl5], S5, meas[sl5]); valid |= m5
# keep the main connected component
lab, nl = ndi.label(valid); sz = ndi.sum(valid, lab, range(1, nl + 1)); valid &= lab == (1 + sz.argmax()); Q[:, ~valid] = 0; src[~valid] = 0; meas &= valid
np.savez_compressed(out, Q=Q, valid=valid, src=src, support=meas, w5_origin=np.array([-y0, -x0]), flank_grid=pgr.astype(np.float32), bridge_kind=kb,
                    u=u, v=v, keepn=keepn, nf=nf, nb=nb, stf=stf, stb=stb)
print('UNION_DONE', out, 'valid mm2 %.1f : W5 %.1f flank %.1f bridge %.1f ; measured %.1f ; %.0fs' % (valid.sum() * 9.362e-3 ** 2, (src == 1).sum() * 9.362e-3 ** 2, (src == 2).sum() * 9.362e-3 ** 2, (src == 3).sum() * 9.362e-3 ** 2, meas.sum() * 9.362e-3 ** 2, time.time() - t0))
