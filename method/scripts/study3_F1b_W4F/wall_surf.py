"""wall_surf.py PROP.npz OUT_PREFIX [u0,u1] [v0,v1] : chart of the propagated F1 sheet (flat part, fold, wall): 3D positions, normals, metric audit,
and validation against the independent F1 chart (distance of F1's measured interface points to the propagated surface)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flib import *
T_ = '/dev/shm/pommeret_fable0358_3/'
z = np.load(sys.argv[1]); out = sys.argv[2]; S = z['S'].astype(np.float64); T = z['T'].astype(np.float64); F = z['found']; v0 = int(z['v0']); p0, d, n, c = (z[k].astype(np.float64) for k in ('p0', 'd', 'n', 'c'))
NV, NU = S.shape; ua, ub = (map(int, sys.argv[3].split(',')) if len(sys.argv) > 3 else (0, NU)); va, vb = (map(int, sys.argv[4].split(',')) if len(sys.argv) > 4 else (v0, v0 + NV))
S = S[va - v0:vb - v0, ua:ub]; T = T[va - v0:vb - v0, ua:ub]; F = F[va - v0:vb - v0, ua:ub]; H, W = S.shape; rows = np.arange(va, vb, dtype=np.float64)
Ss = gb(S, 3); Ts = gb(T, 3)
X = p0[:, None, None] + c[:, None, None] * rows[None, :, None] + d[:, None, None] * Ss[None] - n[:, None, None] * Ts[None]
Xu = np.gradient(X, axis=2); Xv = np.gradient(X, axis=1); lu = np.linalg.norm(Xu, axis=0); lv = np.linalg.norm(Xv, axis=0); cosang = (Xu * Xv).sum(0) / np.maximum(lu * lv, 1e-9)
tx = np.gradient(Ss, axis=1); ty = np.gradient(Ts, axis=1); nr = np.maximum(np.hypot(tx, ty), 1e-9); ain = d[:, None, None] * (ty / nr)[None] - n[:, None, None] * (-tx / nr)[None]     # in-plane air normal
Nn = np.cross(Xu.transpose(1, 2, 0), Xv.transpose(1, 2, 0)).transpose(2, 0, 1); Nn /= np.maximum(np.linalg.norm(Nn, axis=0), 1e-9); sgn = np.sign((Nn * ain).sum(0)); Nn *= np.where(sgn == 0, 1, sgn)[None]
print('chart', (H, W), 'found fraction', F.mean().round(3))
for nm, (a_, b_) in {'flat+fold (u<800)': (0, min(800, W)), 'wall (u>=800)': (min(800, W), W)}.items():
    if b_ - a_ < 10: continue
    print(nm, ': |X_u| q5/50/95', np.percentile(lu[:, a_:b_], [5, 50, 95]).round(3), '|X_v| q5/50/95', np.percentile(lv[:, a_:b_], [5, 50, 95]).round(3), 'shear deg q5/50/95', np.degrees(np.arcsin(np.percentile(cosang[:, a_:b_], [5, 50, 95]))).round(1), 'found', F[:, a_:b_].mean().round(2))
# validation against F1: F1 support points -> frame coordinates -> distance to the surface in the same section
Q = np.load(T_ + 'F1_Q.npy', mmap_mode='r'); g = np.load(T_ + 'F1b_geom.npz'); Sup = g['support']
ys, xs = np.nonzero(Sup[::4, ::4]); ys *= 4; xs *= 4; rel = np.asarray(Q)[:, ys, xs].astype(np.float64) - p0[:, None]; fs = d @ rel; ft = -(n @ rel); fv = c @ rel
m = (fv >= va) & (fv < vb - 1); ys, xs, fs, ft, fv = ys[m], xs[m], fs[m], ft[m], fv[m]; vi = np.round(fv - va).astype(int)
dist = np.full(len(fs), np.nan); uidx = np.zeros(len(fs), int)
for i in np.unique(vi):
    k = np.nonzero(vi == i)[0]; dd = np.hypot(Ss[i][None, :] - fs[k][:, None], Ts[i][None, :] - ft[k][:, None]); j = dd.argmin(1); dist[k] = dd[np.arange(len(k)), j]; uidx[k] = j
print('F1 measured points in the volume:', len(fs)); 
for lo_, hi_ in ((0, 300), (300, 600), (600, 900), (900, 1200), (1200, 1700)):
    k = (uidx >= lo_) & (uidx < hi_) & (dist < 60)
    if k.sum() > 50: print(f'  u {lo_}-{hi_}: n {int(k.sum())}, distance F1 point -> propagated surface: median {np.median(dist[k]):.2f} px, 90% {np.percentile(dist[k], 90):.2f}, frac < 3 px {np.mean(dist[k] < 3):.2f}; F1 x range {int(xs[k].min())}-{int(xs[k].max())}')
near = dist < 3; print('F1 points within 3 px of the propagated surface:', int(near.sum()), 'of', len(dist), '; by F1 row band:')
for y0_ in range(900, 3400, 300):
    k = (ys >= y0_) & (ys < y0_ + 300)
    if k.sum() > 50: print(f'  F1 rows {y0_}-{y0_ + 300}: frac within 3 px {np.mean(near[k]):.2f} (n {int(k.sum())}), u range of matched {uidx[k & near].min() if (k & near).any() else None}-{uidx[k & near].max() if (k & near).any() else None}')
np.savez_compressed(out + '_f1match.npz', ys=ys, xs=xs, u=uidx + ua, v=vi + va, dist=dist.astype(np.float32))
P = X[:, :, ::-1].astype(np.float32); N3 = Nn[:, :, ::-1].astype(np.float16)
np.savez_compressed(out + '_chart.npz', P=P, N=N3, valid=np.ones((H, W), bool), found=F[:, ::-1], ua=ua, ub=ub, va=va, vb=vb, lu=lu[:, ::-1].astype(np.float16), lv=lv[:, ::-1].astype(np.float16), p0=p0, d=d, n=n, c=c)
print('saved', out + '_chart.npz')
