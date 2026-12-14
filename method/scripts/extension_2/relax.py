"""relax.py STATE.npz OUT.npz [g=6] [iters=40] : isometric re-charting of the NEW part of a grow3d state.
The chart built during the growth is a valid parametrisation of the followed face but not an isometric one (its pixels are closer than 1 voxel in 3D).
Here: nodes every g px of that chart ; rest length of every edge (4 neighbours + diagonals) = its 3D length ; nodes of the old chart (X4) are PINNED on their
X4 coordinates ; the free nodes are moved so that every edge takes its 3D length (stress majorisation: each step solves a linear system whose target edge vectors
have the current direction and the 3D length ; first step = directions of the source chart, so no triangle is flipped at the start).
The state is then resampled on the new chart (same canvas, same window). No ink information.
Output state: P, S, cls, it as before, plus srcy/srcx (position of each new-chart pixel in the source chart)."""
import sys, os, time
sys.dont_write_bytecode = True
import numpy as np, numba
from scipy import ndimage as ndi, sparse
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components
s = dict(np.load(sys.argv[1])); out = sys.argv[2]; g = int(sys.argv[3]) if len(sys.argv) > 3 else 6; iters = int(sys.argv[4]) if len(sys.argv) > 4 else 40
P = s['P']; S = s['S']; it = s['it']; H, W = S.shape; t0 = time.time()
hn, wn = H // g, W // g; crop = (slice(0, hn * g), slice(0, wn * g))
blk = lambda a: a[crop].reshape(hn, g, wn, g)
cnt = blk(S.astype(np.float32)).sum((1, 3)); ok = cnt >= 0.5 * g * g
Pn = np.stack([blk(np.where(S, P[c], 0)).sum((1, 3)) / np.maximum(cnt, 1) for c in range(3)])          # node 3D position = mean of the known pixels of its cell
new = blk((S & (it > 0)).astype(np.float32)).sum((1, 3)) > 0; pinned = ok & ~new
ii, jj = np.meshgrid(np.arange(hn), np.arange(wn), indexing='ij'); X = np.stack([jj * g + (g - 1) / 2, ii * g + (g - 1) / 2], -1).astype(np.float64)   # source chart (x, y)
idx = -np.ones((hn, wn), np.int64); idx[ok] = np.arange(ok.sum()); n = int(ok.sum())
E = []; Lr = []
for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
    i0 = np.arange(0, hn - di)[:, None]; j0 = np.arange(max(0, -dj), wn - max(0, dj))[None, :]
    a = idx[i0, j0]; b = idx[i0 + di, j0 + dj]; pa = Pn[:, i0, j0]; pb = Pn[:, i0 + di, j0 + dj]
    m = (a >= 0) & (b >= 0); L = np.linalg.norm(pa - pb, axis=0); l0 = g * np.hypot(di, dj); m &= (L < 2.5 * l0) & (L > 0.02 * l0)     # an edge 2.5 times too long is a jump (tear / other piece): cut
    E.append(np.stack([a[m], b[m]], 1)); Lr.append(L[m])
E = np.concatenate(E); Lr = np.concatenate(Lr); Xf = X[ok]; pin = pinned[ok]
# keep the free nodes connected (through uncut edges) to a pinned node
G = sparse.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)); nc, lab = connected_components(G, directed=False); good = np.isin(lab, np.unique(lab[pin]))
keepE = good[E[:, 0]] & good[E[:, 1]]; E = E[keepE]; Lr = Lr[keepE]; free = good & ~pin; fid = -np.ones(n, np.int64); fid[free] = np.arange(free.sum()); nf = int(free.sum())
print('nodes %d (pinned %d, free %d, dropped %d) edges %d ; median rest length / chart length: %.3f' % (n, pin.sum(), nf, (~good).sum(), len(E), np.median(Lr / np.linalg.norm(Xf[E[:, 0]] - Xf[E[:, 1]], axis=1))), flush=True)
wgt = np.ones(len(E)); a, b = E[:, 0], E[:, 1]
# Laplacian on the free nodes
rows = np.r_[a, b, a, b]; cols = np.r_[a, b, b, a]; vals = np.r_[wgt, wgt, -wgt, -wgt]; Lap = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
Aff = Lap[free][:, free].tocsc() + sparse.identity(nf, format='csc') * 1e-9; Afp = Lap[free][:, pin]; lu = splu(Aff)
U = Xf.copy()
def step(U, first):
    d = (Xf[a] - Xf[b]) if first else (U[a] - U[b]); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9); t = d * Lr[:, None]          # target edge vectors
    rhs = np.zeros((n, 2)); np.add.at(rhs, a, wgt[:, None] * t); np.add.at(rhs, b, -wgt[:, None] * t)
    Un = U.copy(); r = rhs[free] - Afp @ U[pin]; Un[free] = np.stack([lu.solve(r[:, 0]), lu.solve(r[:, 1])], 1); return Un
for k in range(iters):
    U = step(U, k == 0)
    if k in (0, 1, 2, 5, 10, 20, iters - 1):
        cur = np.linalg.norm(U[a] - U[b], axis=1); fe = free[a] | free[b]; r = cur[fe] / Lr[fe]
        print('  it %2d : chart length / 3D length on free edges: median %.3f p5 %.3f p95 %.3f ; beyond +-10%%: %.1f %% ; +-20%%: %.1f %%' % (k, np.median(r), np.percentile(r, 5), np.percentile(r, 95), 100 * (np.abs(r - 1) > .1).mean(), 100 * (np.abs(r - 1) > .2).mean()), flush=True)
# flipped triangles (orientation against the source chart)
Ug = np.full((hn, wn, 2), np.nan); Ug[ok] = U; kept = np.zeros((hn, wn), bool); kept[ok] = good
q = kept[:-1, :-1] & kept[:-1, 1:] & kept[1:, :-1] & kept[1:, 1:]
ar = lambda p0, p1, p2: (p1[..., 0] - p0[..., 0]) * (p2[..., 1] - p0[..., 1]) - (p1[..., 1] - p0[..., 1]) * (p2[..., 0] - p0[..., 0])
a1 = ar(Ug[:-1, :-1], Ug[:-1, 1:], Ug[1:, :-1])[q]; a2 = ar(Ug[1:, 1:], Ug[1:, :-1], Ug[:-1, 1:])[q]; print('flipped triangles: %.2f %%' % (100 * ((a1 <= 0).sum() + (a2 <= 0).sum()) / max(2 * q.sum(), 1)))
# rasterise the quads (two triangles each) : new-chart pixel -> source chart position
@numba.njit(cache=False)
def raster(Ug, X, q, srcx, srcy, Hc, Wc):
    hn, wn = q.shape
    for i in range(hn):
        for j in range(wn):
            if not q[i, j]: continue
            for tri in range(2):
                if tri == 0: v = ((i, j), (i, j + 1), (i + 1, j))
                else: v = ((i + 1, j + 1), (i + 1, j), (i, j + 1))
                x0, y0 = Ug[v[0][0], v[0][1], 0], Ug[v[0][0], v[0][1], 1]; x1, y1 = Ug[v[1][0], v[1][1], 0], Ug[v[1][0], v[1][1], 1]; x2, y2 = Ug[v[2][0], v[2][1], 0], Ug[v[2][0], v[2][1], 1]
                den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
                if abs(den) < 1e-9: continue
                xa = int(np.floor(min(x0, x1, x2))); xb = int(np.ceil(max(x0, x1, x2))); ya = int(np.floor(min(y0, y1, y2))); yb = int(np.ceil(max(y0, y1, y2)))
                for yy in range(max(ya, 0), min(yb + 1, Hc)):
                    for xx in range(max(xa, 0), min(xb + 1, Wc)):
                        l0 = ((y1 - y2) * (xx - x2) + (x2 - x1) * (yy - y2)) / den; l1 = ((y2 - y0) * (xx - x2) + (x0 - x2) * (yy - y2)) / den; l2 = 1 - l0 - l1
                        if l0 >= -1e-6 and l1 >= -1e-6 and l2 >= -1e-6:
                            srcx[yy, xx] = l0 * X[v[0][0], v[0][1], 0] + l1 * X[v[1][0], v[1][1], 0] + l2 * X[v[2][0], v[2][1], 0]
                            srcy[yy, xx] = l0 * X[v[0][0], v[0][1], 1] + l1 * X[v[1][0], v[1][1], 1] + l2 * X[v[2][0], v[2][1], 1]
srcx = np.full((H, W), np.nan, np.float32); srcy = np.full((H, W), np.nan, np.float32)
qn = q & (new[:-1, :-1] | new[:-1, 1:] | new[1:, :-1] | new[1:, 1:])                       # only quads touching new nodes ; the old chart keeps its pixels as they are
raster(np.nan_to_num(Ug), X, qn, srcx, srcy, H, W)
old = S & (it == 0); yy, xx = np.nonzero(old); srcx[yy, xx] = xx; srcy[yy, xx] = yy
f = np.isfinite(srcx); sy = np.clip(np.round(srcy[f]).astype(int), 0, H - 1); sx = np.clip(np.round(srcx[f]).astype(int), 0, W - 1)
S2 = np.zeros((H, W), bool); S2[f] = S[sy, sx]; it2 = np.zeros((H, W), it.dtype); it2[f] = it[sy, sx]; cls2 = np.zeros((H, W), s['cls'].dtype); cls2[f] = s['cls'][sy, sx]
idxn = ndi.distance_transform_edt(~S, return_distances=False, return_indices=True); P2 = np.full((3, H, W), np.nan, np.float32)
for c in range(3):
    filled = P[c][idxn[0], idxn[1]]; P2[c][f] = ndi.map_coordinates(filled, [srcy[f], srcx[f]], order=1, mode='nearest')
P2[:, ~S2] = np.nan
s.update(P=P2, S=S2, it=it2, cls=cls2, srcy=srcy, srcx=srcx); np.savez_compressed(out, **s)
print('relaxed state: known mm2 %.1f (source chart %.1f) ; new pixels mm2 %.1f (source chart %.1f) ; %.0fs' % (S2.sum() * 8.7648e-5, S.sum() * 8.7648e-5, (S2 & (it2 > 0)).sum() * 8.7648e-5, (S & (it > 0)).sum() * 8.7648e-5, time.time() - t0))
