"""p11_reflat.py SRC DST [--st 6] [--rot DEG] : second pass. The snapped surface of SRC (/dev/shm/.../SRC_geom.npz: Q measured on the interface, smooth
fill elsewhere) is flattened again on its own (as-rigid-as-possible, nodes every st px), rigidly put back in the frame of SRC (optionally turned by DEG
as a stability test), and resampled at 1 px per voxel with normals of the measured surface: keep/DST_chart.npz. Also prints the metric audit of both charts."""
import sys, argparse, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi, sparse as sp
from scipy.sparse.linalg import splu
import matplotlib; matplotlib.use('Agg'); import matplotlib.tri as mtri
ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('dst'); ap.add_argument('--st', type=int, default=6); ap.add_argument('--rot', type=float, default=0.0); ap.add_argument('--iters', type=int, default=120); A = ap.parse_args()
D = '/dev/shm/pommeret_fable0358_plaque/'; K = '/dev/shm/pommeret_fable0358_plaque/keep/'
g = np.load(D + '%s_geom.npz' % A.src); Q = g['Q'].astype(np.float64); val = g['valid']; N0 = g['N'].astype(np.float32); ch = np.load(K + '%s_chart.npz' % A.src); H, W = val.shape
def nconv(X, m, sig):
    w = ndi.gaussian_filter(m.astype(np.float64), sig); return np.stack([ndi.gaussian_filter(np.where(m, X[i], 0), sig) / np.maximum(w, 1e-6) for i in range(X.shape[0])])
Xs = nconv(Q, val, 2.0); Xn = nconv(Q, val, 4.0); ve = ndi.binary_erosion(val, iterations=3)
dx = np.gradient(Xn, axis=2); dy = np.gradient(Xn, axis=1); Nn = np.cross(dx, dy, axis=0); Nn /= np.maximum(np.linalg.norm(Nn, axis=0), 1e-9); sgn = np.sign(np.median((Nn * N0).sum(0)[ve])); Nn *= sgn
print('normal sign', sgn, 'median N.N0', np.median((Nn * N0).sum(0)[ve]))
def audit(Xq, m, st=8, name=''):
    G = Xq[:, ::st, ::st]; V = m[::st, ::st]; ey = (G[:, 1:, :-1] - G[:, :-1, :-1]) / st; ex = (G[:, :-1, 1:] - G[:, :-1, :-1]) / st; vc = V[1:, :-1] & V[:-1, :-1] & V[:-1, 1:] & V[1:, 1:]
    E = (ex ** 2).sum(0); F = (ex * ey).sum(0); Gm = (ey ** 2).sum(0); tr_ = E + Gm; det = np.maximum(E * Gm - F ** 2, 0); disc = np.sqrt(np.maximum(tr_ ** 2 / 4 - det, 0)); s1 = np.sqrt(tr_ / 2 + disc); s2 = np.sqrt(np.maximum(tr_ / 2 - disc, 0))
    bad10 = ((s1 > 1.1) | (s2 < 0.9))[vc]; bad20 = ((s1 > 1.2) | (s2 < 0.8))[vc]
    print('%s: cells of %d px: %d ; beyond 10%%: %.2f %% ; beyond 20%%: %.2f %% ; stretch along x p1-p99 %.3f-%.3f, along y %.3f-%.3f ; 3D area %.1f mm2' % (name, st, vc.sum(), 100 * bad10.mean(), 100 * bad20.mean(), *np.percentile(np.sqrt(E)[vc], [1, 99]), *np.percentile(np.sqrt(Gm)[vc], [1, 99]), np.sqrt(det)[vc].sum() * st * st * 8.7648e-5))
    return s1, s2, vc
audit(Xs, ve, 8, A.src + ' (first chart, snapped surface)')
st = A.st; yi = np.arange(0, H, st); xi = np.arange(0, W, st); V = ve[np.ix_(yi, xi)]; nid = -np.ones(V.shape, int); nid[V] = np.arange(V.sum())
quad = V[:-1, :-1] & V[1:, :-1] & V[:-1, 1:] & V[1:, 1:]; qi, qj = np.nonzero(quad)
T = np.concatenate([np.stack([nid[qi, qj], nid[qi + 1, qj], nid[qi, qj + 1]], 1), np.stack([nid[qi + 1, qj], nid[qi + 1, qj + 1], nid[qi, qj + 1]], 1)])
used = np.zeros(V.sum(), bool); used[T.ravel()] = True; remap = -np.ones(V.sum(), int); remap[used] = np.arange(used.sum()); T = remap[T]; gi, gj = np.nonzero(V); gi, gj = gi[used], gj[used]
p3 = Xs[:, yi[gi], xi[gj]].T; nv = len(p3); uv0 = np.stack([xi[gj].astype(np.float64), yi[gi].astype(np.float64)], 1); uv = uv0.copy(); print('mesh nodes', nv, 'triangles', len(T))
e1 = p3[T[:, 1]] - p3[T[:, 0]]; e2 = p3[T[:, 2]] - p3[T[:, 0]]; l1 = np.linalg.norm(e1, axis=1); x2 = (e2 * e1).sum(1) / l1; y2 = np.sqrt(np.maximum((e2 ** 2).sum(1) - x2 ** 2, 1e-12))
xr = np.zeros((len(T), 3, 2)); xr[:, 1, 0] = l1; xr[:, 2, 0] = x2; xr[:, 2, 1] = y2; _a = uv[T[:, 1]] - uv[T[:, 0]]; _b = uv[T[:, 2]] - uv[T[:, 0]]; xr[(_a[:, 0] * _b[:, 1] - _a[:, 1] * _b[:, 0]) < 0, :, 1] *= -1
def cot(a_, b_): return np.clip((a_ * b_).sum(1) / np.maximum(np.abs(a_[:, 0] * b_[:, 1] - a_[:, 1] * b_[:, 0]), 1e-9), -5, 20)
Wt = np.zeros((len(T), 3))
for k in range(3): Wt[:, k] = 0.5 * cot(xr[:, k] - xr[:, (k + 2) % 3], xr[:, (k + 1) % 3] - xr[:, (k + 2) % 3])
Wt = np.maximum(Wt, 1e-4); I = []; J = []; Vv = []
for k in range(3):
    i, j = T[:, k], T[:, (k + 1) % 3]; w_ = Wt[:, k]; I += [i, j, i, j]; J += [i, j, j, i]; Vv += [w_, w_, -w_, -w_]
lu = splu(sp.csc_matrix((np.concatenate(Vv), (np.concatenate(I), np.concatenate(J))), shape=(nv, nv)) + 1e-9 * sp.eye(nv, format='csc'))
def sing(uv):
    Dm = np.stack([xr[:, 1] - xr[:, 0], xr[:, 2] - xr[:, 0]], 2); Du = np.stack([uv[T[:, 1]] - uv[T[:, 0]], uv[T[:, 2]] - uv[T[:, 0]]], 2); return np.linalg.svd(Du @ np.linalg.inv(Dm), compute_uv=False)
for it in range(A.iters):
    S_ = np.zeros((len(T), 2, 2))
    for k in range(3):
        i, j = k, (k + 1) % 3; S_ += Wt[:, k, None, None] * (uv[T[:, i]] - uv[T[:, j]])[:, :, None] * (xr[:, i] - xr[:, j])[:, None, :]
    th = np.arctan2(S_[:, 1, 0] - S_[:, 0, 1], S_[:, 0, 0] + S_[:, 1, 1]); R = np.stack([np.stack([np.cos(th), -np.sin(th)], 1), np.stack([np.sin(th), np.cos(th)], 1)], 1); rhs = np.zeros((nv, 2))
    for k in range(3):
        i, j = k, (k + 1) % 3; d = Wt[:, k, None] * np.einsum('tij,tj->ti', R, xr[:, i] - xr[:, j]); np.add.at(rhs, T[:, i], d); np.add.at(rhs, T[:, j], -d)
    uv = np.stack([lu.solve(rhs[:, 0]), lu.solve(rhs[:, 1])], 1)
    if it % 40 == 0 or it == A.iters - 1:
        sv = sing(uv); print('iter', it, 'triangles beyond 10%%: %.3f %% ; 20%%: %.3f %%' % (100 * ((sv.max(1) > 1.1) | (sv.min(1) < 0.9)).mean(), 100 * ((sv.max(1) > 1.2) | (sv.min(1) < 0.8)).mean()), flush=True)
# rigid placement on the first chart (Procrustes), plus the optional test rotation
Am = uv - uv.mean(0); Bm = uv0 - uv0.mean(0); Uh, Sh, Vh = np.linalg.svd(Am.T @ Bm); Rr = Uh @ Vh
if np.linalg.det(Rr) < 0: raise SystemExit('mirror')
uv = Am @ Rr + uv0.mean(0); print('displacement of nodes between the two flattenings (px): median %.1f p90 %.1f max %.1f' % tuple(np.percentile(np.linalg.norm(uv - uv0, axis=1), [50, 90, 100])))
if A.rot:
    t = np.radians(A.rot); Rt = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); uv = (uv - uv.mean(0)) @ Rt.T + uv.mean(0)
u0 = np.floor(uv[:, 0].min()) - 2; v0 = np.floor(uv[:, 1].min()) - 2; Wd = int(np.ceil(uv[:, 0].max()) - u0) + 3; Hd = int(np.ceil(uv[:, 1].max()) - v0) + 3
tri = mtri.Triangulation(uv[:, 0] - u0, uv[:, 1] - v0, T); yy, xx = np.mgrid[0:Hd, 0:Wd]
fy = mtri.LinearTriInterpolator(tri, yi[gi].astype(float))(xx, yy); fx = mtri.LinearTriInterpolator(tri, xi[gj].astype(float))(xx, yy); vch = ~np.ma.getmaskarray(fy); fy = np.ma.filled(fy, 0); fx = np.ma.filled(fx, 0)
X15 = nconv(Q, val, 1.5); Pc = np.stack([ndi.map_coordinates(X15[i], [fy, fx], order=1) for i in range(3)]).astype(np.float32); Nc = np.stack([ndi.map_coordinates(Nn[i], [fy, fx], order=1) for i in range(3)]); Nc /= np.maximum(np.linalg.norm(Nc, axis=0), 1e-9)
samp = lambda a, o=1: ndi.map_coordinates(a.astype(np.float32), [fy, fx], order=o)
np.savez_compressed(K + '%s_chart.npz' % A.dst, P=Pc, N=Nc.astype(np.float16), valid=vch, lab=np.where(vch, samp(ch['lab'], 0), 255).astype(np.uint8), cc=samp(ch['cc']), ss=samp(ch['ss']), src_y=fy.astype(np.float32), src_x=fx.astype(np.float32), origin=np.array([u0, v0]))
audit(Pc.astype(np.float64), ndi.binary_erosion(vch, iterations=3), 8, A.dst + ' (second chart)'); print('chart', Hd, Wd)
