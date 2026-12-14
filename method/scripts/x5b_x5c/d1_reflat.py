"""d1_reflat.py [RAD=150] : local re-flattening of the corrected surface (keep/COR.npz) and new mesh nodes.  Geometry only.
Nodes = the mesh nodes (every 4th chart pixel).  Region R = nodes within RAD px of a corrected pixel or of the new surface of the bay.  The nodes of R that touch the
unchanged mesh (2 rings) are HELD on their X5 chart coordinates ; the others are free (the free border is the border of the mesh, e.g. the open side of the bay).
Energy: as-rigid-as-possible on the true 3-D triangles of the corrected surface (local / global iterations, as in f2x_fibflat.py of fable0358_x5, without fibre term:
the rows of X5 are held all around).  Result: chart coordinates (u, v) of the nodes of R ; the new chart is obtained by inverting x -> x + d(x) (fixed point), so that
new pixel X shows the corrected surface at the source point s with s + d(s) = X.  Outside R the chart of X5 is unchanged, pixel for pixel.
-> keep/X5b_geom.npz : Q (3-D position of every chart pixel), N, valid, srcx, srcy, moved (pixels whose 3-D point differs from X5), hs_at_pixel, bay, x5valid."""
import sys, json, time, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi, sparse as sp
from scipy.sparse.linalg import factorized
RAD = int(sys.argv[1]) if len(sys.argv) > 1 else 150; st = 4; t0 = time.time()
C = np.load('keep/COR.npz'); P = C['P'].astype(np.float64); Nn_ = C['N']; valid = C['valid']; hs = C['hs']; bay = C['bay']; x5valid = C['x5valid']; H, W = valid.shape
S = (np.abs(hs) > 1e-3) | bay; Sn = np.zeros(((H - 1) // st + 1, (W - 1) // st + 1), bool)
ys, xs = np.nonzero(S); Sn[np.clip(np.round(ys / st).astype(int), 0, Sn.shape[0] - 1), np.clip(np.round(xs / st).astype(int), 0, Sn.shape[1] - 1)] = True
Vn = valid[::st, ::st].copy(); Rn = (ndi.distance_transform_edt(~Sn) <= RAD / st) & Vn
lab, n = ndi.label(Rn); keep = np.zeros(n + 1, bool); keep[np.unique(lab[Sn & Rn])] = True; keep[0] = False; Rn = keep[lab]
pin = Rn & ndi.binary_dilation(Vn & ~Rn, iterations=2); free = Rn & ~pin
idx = -np.ones(Vn.shape, np.int64); idx[Rn] = np.arange(Rn.sum()); Nn = int(Rn.sum()); ny, nx = np.nonzero(Rn); X = P[:, ny * st, nx * st].T; cx = nx * float(st); cy = ny * float(st)
A_, B_, C_, D_ = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]; ok = (A_ >= 0) & (B_ >= 0) & (C_ >= 0) & (D_ >= 0)
T = np.concatenate([np.stack([A_[ok], B_[ok], C_[ok]], 1), np.stack([B_[ok], D_[ok], C_[ok]], 1)])
P1, P2, P3 = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]; e12 = P2 - P1; e13 = P3 - P1; L = np.linalg.norm(e12, axis=1); ex = e12 / np.maximum(L, 1e-9)[:, None]
x3 = (e13 * ex).sum(1); y3 = np.linalg.norm(e13 - x3[:, None] * ex, axis=1); area = 0.5 * L * y3; good = (area > 1e-2) & np.isfinite(area); T = T[good]; L = L[good]; x3 = x3[good]; y3 = y3[good]; area = area[good]; nt = len(T)
xs_ = np.stack([np.zeros(nt), L, x3], 1); ys_ = np.stack([np.zeros(nt), np.zeros(nt), y3], 1)
Wc = np.stack([ys_[:, 1] - ys_[:, 2], ys_[:, 2] - ys_[:, 0], ys_[:, 0] - ys_[:, 1]], 1) / (2 * area[:, None]); Zc = np.stack([xs_[:, 2] - xs_[:, 1], xs_[:, 0] - xs_[:, 2], xs_[:, 1] - xs_[:, 0]], 1) / (2 * area[:, None])
ri = np.repeat(np.arange(nt), 3); Dx = sp.csr_matrix((Wc.ravel(), (ri, T.ravel())), shape=(nt, Nn)); Dy = sp.csr_matrix((Zc.ravel(), (ri, T.ravel())), shape=(nt, Nn))
used = np.zeros(Nn, bool); used[T.ravel()] = True; fr = free[ny, nx] & used; pn = ~fr
print('region R: %d nodes (%.1f mm2), held %d, free %d, triangles %d' % (Nn, Nn * (st * 9.362e-3) ** 2, pn.sum(), fr.sum(), nt), flush=True)
u = cx.copy(); v = cy.copy(); sA = sp.diags(area); Lm = (Dx.T @ sA @ Dx + Dy.T @ sA @ Dy).tocsc() + sp.diags(np.full(Nn, 1e-9)); Lff = Lm[fr][:, fr].tocsc(); Lfp = Lm[fr][:, pn]; solve = factorized(Lff); Dxf = Dx[:, fr]; Dyf = Dy[:, fr]
def stats(tag, sel=None):
    j11 = Dx @ u; j12 = Dy @ u; j21 = Dx @ v; j22 = Dy @ v; dt = j11 * j22 - j12 * j21; fro2 = j11 ** 2 + j12 ** 2 + j21 ** 2 + j22 ** 2
    s1 = np.sqrt(np.maximum((fro2 + np.sqrt(np.maximum(fro2 ** 2 - 4 * dt ** 2, 0))) / 2, 0)); s2 = np.abs(dt) / np.maximum(s1, 1e-9); m = np.ones(nt, bool) if sel is None else sel
    # s1, s2 = singular values of the map 3-D -> chart ; the chart is isometric where both are 1
    print('%s: flipped %.5f | triangles beyond 10%% : %.4f, beyond 20%% : %.4f | sigma q1/50/99 %s' % (tag, float((dt[m] <= 0).mean()), float(((s1 > 1.1) | (s2 < 0.9))[m].mean()), float(((s1 > 1.2) | (s2 < 0.8))[m].mean()), np.percentile(np.r_[s1[m], s2[m]], [1, 50, 99]).round(3)), flush=True)
    return s1, s2
tri_moved = (np.abs(hs[(cy[T].mean(1)).astype(int), (cx[T].mean(1)).astype(int)]) > 2) | bay[(cy[T].mean(1)).astype(int), (cx[T].mean(1)).astype(int)]
stats('start, all triangles of R'); stats('start, moved part and bay', tri_moved)
for it in range(300):
    j11 = Dx @ u; j12 = Dy @ u; j21 = Dx @ v; j22 = Dy @ v; rt = np.arctan2(j21 - j12, j11 + j22); c_, s_ = np.cos(rt), np.sin(rt)
    u[fr] = solve(Dxf.T @ (area * c_) + Dyf.T @ (area * -s_) - Lfp @ u[pn]); v[fr] = solve(Dxf.T @ (area * s_) + Dyf.T @ (area * c_) - Lfp @ v[pn])
    if it in (0, 49, 149, 299): stats('iteration %d' % (it + 1))
s1, s2 = stats('final, all triangles of R'); stats('final, moved part and bay', tri_moved)
du = u - cx; dv = v - cy; print('displacement of the free nodes (px): |d| q50/90/99/max %s ; dx q5/50/95 %s ; dy q5/50/95 %s' % (np.percentile(np.hypot(du, dv)[fr], [50, 90, 99, 100]).round(1), np.percentile(du[fr], [5, 50, 95]).round(1), np.percentile(dv[fr], [5, 50, 95]).round(1)))
# ---- new chart: exact inverse of the piecewise-linear map (node (x, y) -> (u, v)) through its triangles
import matplotlib.tri as mtri
ys, xs = np.nonzero(Rn); m_ = int(np.ceil(np.abs(np.r_[du, dv]).max())) + 12; b0, b1, d0, d1 = max(0, ys.min() * st - m_), min(H, ys.max() * st + m_ + 1), max(0, xs.min() * st - m_), min(W, xs.max() * st + m_ + 1)
YY, XX = np.mgrid[b0:b1, d0:d1].astype(np.float64)
tri_new = mtri.Triangulation(u, v, T); tri_old = mtri.Triangulation(cx, cy, T)
fx = mtri.LinearTriInterpolator(tri_new, cx)(XX, YY); fy = mtri.LinearTriInterpolator(tri_new, cy)(XX, YY); inside_new = ~np.ma.getmaskarray(fx)
inside_old = tri_old.get_trifinder()(XX, YY) >= 0
sx_ = np.where(inside_new, np.ma.filled(fx, 0.0), XX); sy_ = np.where(inside_new, np.ma.filled(fy, 0.0), YY)
gone = ~inside_new & inside_old                       # chart pixels that R leaves (its border has moved): no surface there any more
print('new chart: %d pixels inside the re-flattened triangles, %d pixels left by the region, %d new pixels' % (inside_new.sum(), gone.sum(), (inside_new & ~inside_old).sum()))
ident = (~inside_new & ~inside_old) | (inside_new & (np.abs(sx_ - XX) < 1e-6) & (np.abs(sy_ - YY) < 1e-6)); sx_[ident] = XX[ident]; sy_[ident] = YY[ident]
idn = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True); Pf = C['P'][:, idn[0], idn[1]]; Nf = Nn_[:, idn[0], idn[1]]
Q = C['P'].copy(); NQ = Nn_.copy(); vnew = valid.copy(); srcx = np.tile(np.arange(W, dtype=np.float32), (H, 1)); srcy = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W)); hsn = hs.copy(); bayn = bay.copy(); x5n = x5valid.copy()
vb = ndi.map_coordinates(valid.astype(np.float32), [sy_, sx_], order=1, mode='constant', cval=0) > 0.5; vb = np.where(ident, valid[b0:b1, d0:d1], vb); vb &= ~gone
Qb = np.stack([ndi.map_coordinates(Pf[i], [sy_, sx_], order=1, mode='nearest') for i in range(3)]); Nb = np.stack([ndi.map_coordinates(Nf[i], [sy_, sx_], order=1, mode='nearest') for i in range(3)]); Nb /= np.maximum(np.linalg.norm(Nb, axis=0), 1e-8)
Q[:, b0:b1, d0:d1] = np.where(ident[None], Q[:, b0:b1, d0:d1], Qb); NQ[:, b0:b1, d0:d1] = np.where(ident[None], NQ[:, b0:b1, d0:d1], Nb); vnew[b0:b1, d0:d1] = vb; srcx[b0:b1, d0:d1] = sx_; srcy[b0:b1, d0:d1] = sy_
hsn[b0:b1, d0:d1] = np.where(ident, hs[b0:b1, d0:d1], ndi.map_coordinates(hs, [sy_, sx_], order=1, mode='nearest')); bayn[b0:b1, d0:d1] = np.where(ident, bay[b0:b1, d0:d1], ndi.map_coordinates(bay.astype(np.float32), [sy_, sx_], order=1, mode='constant') > 0.5)
x5n[b0:b1, d0:d1] = np.where(ident, x5valid[b0:b1, d0:d1], ndi.map_coordinates(x5valid.astype(np.float32), [sy_, sx_], order=1, mode='constant') > 0.5)
Q[:, ~vnew] = 0; NQ[:, ~vnew] = 0
g = np.load('keep/A_chart.npz'); moved = vnew & ((np.abs(Q - g['P']).max(0) > 1e-4) | ~g['valid']); print('pixels whose 3-D point differs from X5: %.2f mm2 ; new chart valid %.2f mm2 (X5 %.2f)' % (moved.sum() * 9.362e-3 ** 2, vnew.sum() * 9.362e-3 ** 2, g['valid'].sum() * 9.362e-3 ** 2))
np.savez('keep/X5b_geom.npz', Q=Q.astype(np.float32), N=NQ.astype(np.float32), valid=vnew, srcx=srcx, srcy=srcy, moved=moved, hs=hsn, bay=bayn, x5valid=x5n, Rn=Rn, pin=pin, box=np.array([b0, b1, d0, d1]))
np.savez_compressed('keep/reflat_nodes.npz', ny=ny, nx=nx, u=u, v=v, free=fr, s1=s1, s2=s2, T=T); print('REFLAT_DONE %.0fs' % (time.time() - t0))
