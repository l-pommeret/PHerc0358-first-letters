"""p6_surface.py TAG [--st 6] [--sig 2.5] : guide surface from keep/curves.npz -> 3D, smoothing, as-rigid-as-possible flattening of this piece alone,
rows of the lower limb put horizontal, chart at 1 px per voxel: keep/TAG_chart.npz (P, N zyx, valid, lab, cc, ss)."""
import sys, argparse, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi, sparse as sp
from scipy.sparse.linalg import splu
import matplotlib; matplotlib.use('Agg'); import matplotlib.tri as mtri
ap = argparse.ArgumentParser(); ap.add_argument('tag'); ap.add_argument('--st', type=int, default=6); ap.add_argument('--sig', type=float, default=2.5); ap.add_argument('--iters', type=int, default=150)
ap.add_argument('--curves', default='curves.npz'); A = ap.parse_args()
PO = '/workdir/pommeret/ink0306/prix_out/'; K = '/dev/shm/pommeret_fable0358_plaque/keep/'
f = np.load(PO + 'fable0358_avantbeta/keep/FV_frame.npz'); o, tr, tc, n = [f[k].astype(np.float64) for k in ('o', 'tr', 'tc', 'n')]
g = np.load(K + A.curves); P2 = g['P'].astype(np.float64); L = g['L']; CLO, CHI, SFL, SRI = g['box']; nc, ns = L.shape
fin = np.isfinite(P2[..., 0])
# fill missing sections / small gaps along c (linear), only inside the span covered on both sides
for k in range(2):
    arr = P2[..., k]; idx = np.arange(nc)
    for j in range(ns):
        col = arr[:, j]; w = np.isfinite(col)
        if w.sum() > 10 and not w.all():
            lo, hi = idx[w][0], idx[w][-1]; mid = (~w) & (idx > lo) & (idx < hi)
            gaps, ng = ndi.label(mid)
            if ng:
                sz = ndi.sum(mid, gaps, np.arange(1, ng + 1)); small = np.isin(gaps, np.nonzero(sz <= 6)[0] + 1); col[small] = np.interp(idx[small], idx[w], col[w])
valid = np.isfinite(P2[..., 0]) & np.isfinite(P2[..., 1]); print('valid nodes', valid.sum(), 'filled', (valid & ~fin).sum())
cc = np.broadcast_to(np.arange(CLO, CHI, dtype=np.float64)[:, None], (nc, ns)); ss = np.broadcast_to(np.arange(-SFL, SRI + 1, dtype=np.float64)[None], (nc, ns))
X = o[:, None, None] + np.nan_to_num(P2[..., 0])[None] * tr[:, None, None] + np.nan_to_num(P2[..., 1])[None] * n[:, None, None] + cc[None] * tc[:, None, None]
w = ndi.gaussian_filter(valid.astype(np.float64), A.sig); Xs = np.stack([ndi.gaussian_filter(np.where(valid, X[i], 0), A.sig) / np.maximum(w, 1e-6) for i in range(3)])
ve = ndi.binary_erosion(valid, iterations=2)
# normals from the smoothed surface (sigma 4 more for the normal field)
w2 = ndi.gaussian_filter(valid.astype(np.float64), 4.0); Xn = np.stack([ndi.gaussian_filter(np.where(valid, X[i], 0), 4.0) / np.maximum(w2, 1e-6) for i in range(3)])
ds = np.gradient(Xn, axis=2); dc = np.gradient(Xn, axis=1); Nn = np.cross(ds, dc, axis=0); Nn /= np.maximum(np.linalg.norm(Nn, axis=0), 1e-9)
far = ve & (ss < -500) & (np.abs(cc) < 150); sgn = np.sign(np.median((Nn * n[:, None, None]).sum(0)[far])); Nn *= sgn
print('normal sign', sgn, 'floor N.n median', np.median((Nn * n[:, None, None]).sum(0)[far]), ' rising N.tr median', np.median((Nn * tr[:, None, None]).sum(0)[ve & (ss > 300)]))
# decimated mesh
st = A.st; ci = np.arange(0, nc, st); si = np.arange(0, ns, st); V = ve[np.ix_(ci, si)]; nid = -np.ones(V.shape, int); nid[V] = np.arange(V.sum())
quad = V[:-1, :-1] & V[1:, :-1] & V[:-1, 1:] & V[1:, 1:]; qi, qj = np.nonzero(quad)
t1 = np.stack([nid[qi, qj], nid[qi + 1, qj], nid[qi, qj + 1]], 1); t2 = np.stack([nid[qi + 1, qj], nid[qi + 1, qj + 1], nid[qi, qj + 1]], 1); T = np.concatenate([t1, t2])
used = np.zeros(V.sum(), bool); used[T.ravel()] = True; remap = -np.ones(V.sum(), int); remap[used] = np.arange(used.sum()); T = remap[T]
gi, gj = np.nonzero(V); gi, gj = gi[used], gj[used]; p3 = Xs[:, ci[gi], si[gj]].T; nv = len(p3); print('mesh nodes', nv, 'triangles', len(T))
uv = np.stack([-(si[gj] - SFL).astype(np.float64), ci[gi].astype(np.float64) + CLO], 1)  # u = -s (lower limb to the right), v = c
# reference triangles
e1 = p3[T[:, 1]] - p3[T[:, 0]]; e2 = p3[T[:, 2]] - p3[T[:, 0]]; l1 = np.linalg.norm(e1, axis=1); x2 = (e2 * e1).sum(1) / l1; y2 = np.sqrt(np.maximum((e2 ** 2).sum(1) - x2 ** 2, 1e-12))
xr = np.zeros((len(T), 3, 2)); xr[:, 1, 0] = l1; xr[:, 2, 0] = x2; xr[:, 2, 1] = y2
_e1 = uv[T[:, 1]] - uv[T[:, 0]]; _e2 = uv[T[:, 2]] - uv[T[:, 0]]; ar0 = _e1[:, 0] * _e2[:, 1] - _e1[:, 1] * _e2[:, 0]; xr[ar0 < 0, :, 1] *= -1; print('initial orientation: negative-area triangles', (ar0 < 0).mean())
def cot(a_, b_):
    cr = np.abs(a_[:, 0] * b_[:, 1] - a_[:, 1] * b_[:, 0]); return np.clip((a_ * b_).sum(1) / np.maximum(cr, 1e-9), -5, 20)
W = np.zeros((len(T), 3))
for k in range(3):
    i, j, l = k, (k + 1) % 3, (k + 2) % 3; W[:, k] = 0.5 * cot(xr[:, i] - xr[:, l], xr[:, j] - xr[:, l])  # weight of edge (i, j), opposite l
W = np.maximum(W, 1e-4)
I = []; J = []; Vv = []
for k in range(3):
    i, j = T[:, k], T[:, (k + 1) % 3]; w_ = W[:, k]; I += [i, j, i, j]; J += [i, j, j, i]; Vv += [w_, w_, -w_, -w_]
Lap = sp.csc_matrix((np.concatenate(Vv), (np.concatenate(I), np.concatenate(J))), shape=(nv, nv)) + 1e-9 * sp.eye(nv, format='csc'); lu = splu(Lap)
def sing(uv):
    # singular values of the map reference triangle -> uv
    Dm = np.stack([xr[:, 1] - xr[:, 0], xr[:, 2] - xr[:, 0]], 2); Du = np.stack([uv[T[:, 1]] - uv[T[:, 0]], uv[T[:, 2]] - uv[T[:, 0]]], 2); J_ = Du @ np.linalg.inv(Dm); return np.linalg.svd(J_, compute_uv=False), np.linalg.det(J_)
for it in range(A.iters):
    S_ = np.zeros((len(T), 2, 2))
    for k in range(3):
        i, j = k, (k + 1) % 3; du = uv[T[:, i]] - uv[T[:, j]]; dx = xr[:, i] - xr[:, j]; S_ += W[:, k, None, None] * du[:, :, None] * dx[:, None, :]
    th = np.arctan2(S_[:, 1, 0] - S_[:, 0, 1], S_[:, 0, 0] + S_[:, 1, 1]); cth, sth = np.cos(th), np.sin(th); R = np.stack([np.stack([cth, -sth], 1), np.stack([sth, cth], 1)], 1)
    rhs = np.zeros((nv, 2))
    for k in range(3):
        i, j = k, (k + 1) % 3; d = W[:, k, None] * np.einsum('tij,tj->ti', R, xr[:, i] - xr[:, j]); np.add.at(rhs, T[:, i], d); np.add.at(rhs, T[:, j], -d)
    new = np.stack([lu.solve(rhs[:, 0]), lu.solve(rhs[:, 1])], 1); step = np.abs(new - uv - (new - uv).mean(0)).max(); uv = new
    if it % 25 == 0 or it == A.iters - 1:
        sv, det = sing(uv); print('iter', it, 'max step %.3f' % step, 'tri beyond 10%%: %.3f %%  beyond 20%%: %.3f %%  flipped %.4f %%' % (100 * ((sv.max(1) > 1.1) | (sv.min(1) < 0.9)).mean(), 100 * ((sv.max(1) > 1.2) | (sv.min(1) < 0.8)).mean(), 100 * (det < 0).mean()), flush=True)
sv, det = sing(uv)
# rows of the lower limb horizontal: (u, v) ~ (a, c) on the lower limb right of the fold
aa = (p3 - o) @ tr; cc3 = (p3 - o) @ tc; selr = (si[gj] - SFL < -350) & (np.abs(ci[gi] + CLO) < 250)
Am = np.stack([aa[selr] - aa[selr].mean(), cc3[selr] - cc3[selr].mean()], 1); Bm = uv[selr] - uv[selr].mean(0); Hm = Am.T @ Bm; Uh, Sh, Vh = np.linalg.svd(Hm); Rr = (Uh @ Vh).T
print('alignment rotation deg %.2f det %.3f residual px %.2f' % (np.degrees(np.arctan2(Rr[1, 0], Rr[0, 0])), np.linalg.det(Rr), np.sqrt(((Bm - Am @ Rr.T) ** 2).sum(1).mean())))
if np.linalg.det(Rr) < 0: raise SystemExit('mirror!')
uv = (uv - uv[selr].mean(0)) @ Rr + np.array([aa[selr].mean(), cc3[selr].mean()])   # chart coordinates = fold (a, c) on the lower limb
u0 = np.floor(uv[:, 0].min()) - 2; v0 = np.floor(uv[:, 1].min()) - 2; Wd = int(np.ceil(uv[:, 0].max()) - u0) + 3; Hd = int(np.ceil(uv[:, 1].max()) - v0) + 3; print('chart', Hd, Wd, 'origin u0 v0', u0, v0)
_q1 = uv[T[:, 1]] - uv[T[:, 0]]; _q2 = uv[T[:, 2]] - uv[T[:, 0]]; _ar = _q1[:, 0] * _q2[:, 1] - _q1[:, 1] * _q2[:, 0]; good = (_ar * np.sign(np.median(_ar))) > 1e-3; print('triangles dropped (flipped or degenerate):', int((~good).sum()))
yy, xx = np.mgrid[0:Hd, 0:Wd]
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
itp = LinearNDInterpolator(np.stack([uv[:, 0] - u0, uv[:, 1] - v0], 1), np.stack([ci[gi].astype(float), si[gj].astype(float)], 1)); r = itp(np.stack([xx.ravel(), yy.ravel()], 1)); fc = r[:, 0].reshape(Hd, Wd); fs = r[:, 1].reshape(Hd, Wd)
dn, _ = cKDTree(np.stack([uv[:, 0] - u0, uv[:, 1] - v0], 1)).query(np.stack([xx.ravel(), yy.ravel()], 1), workers=6); dn = dn.reshape(Hd, Wd)
vch = np.isfinite(fc) & (dn <= 0.75 * st); fc = np.nan_to_num(fc); fs = np.nan_to_num(fs); vch &= ve[np.clip(np.round(fc).astype(int), 0, nc - 1), np.clip(np.round(fs).astype(int), 0, ns - 1)]
Pc = np.stack([ndi.map_coordinates(Xs[i], [fc, fs], order=1) for i in range(3)]).astype(np.float32); Nc = np.stack([ndi.map_coordinates(Nn[i], [fc, fs], order=1) for i in range(3)]); Nc /= np.maximum(np.linalg.norm(Nc, axis=0), 1e-9)
lab = L[np.clip(np.round(fc).astype(int), 0, nc - 1), np.clip(np.round(fs).astype(int), 0, ns - 1)]; lab[~vch] = 255
# per-triangle stretch rasterised (max |sv-1|)
dist = np.maximum(sv.max(1) - 1, 1 - sv.min(1)); cen = uv[T].mean(1) - np.array([u0, v0])
np.savez_compressed(K + '%s_chart.npz' % A.tag, P=Pc, N=Nc.astype(np.float16), valid=vch, lab=lab, cc=(fc + CLO).astype(np.float32), ss=(fs - SFL).astype(np.float32), origin=np.array([u0, v0]), tri_cen=cen.astype(np.float32), tri_dist=dist.astype(np.float32))
print('chart valid mm2 %.1f ; triangles beyond 10%% %.3f %% / 20%% %.3f %%' % (vch.sum() * 8.7648e-5, 100 * (dist > 0.1).mean(), 100 * (dist > 0.2).mean()))
