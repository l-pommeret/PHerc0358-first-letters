"""grow3d.py GEOM.npz OUT.npz [--step 4] [--pad 320] [--iters 400] : CT-only growth of the exposed air->papyrus face in 3D,
on the (near-isometric) grid of a flattened chart. New nodes are predicted by extrapolation from two aligned known neighbours,
snapped along the transported normal to the nearest papyrus->air crossing (threshold 100, >= 2 voxels of air < 92 beyond it),
accepted only if several surrounding profiles agree on a common plane. The front may turn freely in 3D (folds). No ink model."""
import sys, os, argparse, time, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
ap = argparse.ArgumentParser(); ap.add_argument('geom'); ap.add_argument('out'); ap.add_argument('--step', type=int, default=4); ap.add_argument('--pad', type=int, default=320)
ap.add_argument('--iters', type=int, default=400); ap.add_argument('--maxsnap', type=float, default=3.0); ap.add_argument('--maxang', type=float, default=25.0); a = ap.parse_args()
vols = []
for p in ['keep/volU.npy', 'keep/volD.npy', 'keep/volE.npy']:
    if os.path.exists(p.replace('.npy', '_origin.npy')): vols.append((np.load(p, mmap_mode='r'), np.load(p.replace('.npy', '_origin.npy')).astype(np.float32)))
def sample(pts):
    """pts (...,3) zyx -> values, 0 outside the loaded boxes"""
    sh = pts.shape[:-1]; p = pts.reshape(-1, 3).astype(np.float32); out = np.zeros(len(p), np.float32); done = np.zeros(len(p), bool)
    for A, o in vols:
        q = p - o; m = ~done & np.all((q >= 0) & (q <= np.array(A.shape, np.float32) - 1.001), axis=1)
        if m.any(): out[m] = ndi.map_coordinates(A, q[m].T, order=1, mode='nearest', prefilter=False, output=np.float32); done |= m
    return out.reshape(sh), done.reshape(sh)
g = np.load(a.geom); st = a.step; pad = a.pad
Q0 = g['Q'][:, ::st, ::st].astype(np.float32); N0 = g['N'][:, ::st, ::st].astype(np.float32); S0 = ndi.binary_erosion(g['support'], iterations=2)[::st, ::st] & g['valid'][::st, ::st]
Q = np.pad(Q0, ((0, 0), (pad, pad), (pad, pad))); N = np.pad(N0, ((0, 0), (pad, pad), (pad, pad))); V = np.pad(S0, pad); init = V.copy(); H, W = V.shape
birth = np.full((H, W), -1, np.int16); birth[V] = 0; yy, xx = np.mgrid[:H, :W]; lastcnt = np.zeros((H, W), np.float32)
ts = np.arange(-6, 6.01, 0.5, dtype=np.float32); OFFS = np.array([(0, 0), (-2.5, 0), (2.5, 0), (0, -2.5), (0, 2.5)], np.float32)
DIRS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]; t0 = time.time(); cosmax = np.cos(np.radians(a.maxang))
def neighbours(mask_new, r):
    return ndi.binary_dilation(mask_new, structure=np.ones((2 * r + 1, 2 * r + 1), bool)) & ~V
cand = neighbours(V, 1); tried = np.zeros((H, W), np.int16)
for it in range(1, a.iters + 1):
    cy, cx = np.nonzero(cand)
    if not len(cy): break
    ps = np.zeros((len(cy), 3), np.float32); nsum = np.zeros((len(cy), 3), np.float32); cnt = np.zeros(len(cy), np.int16)
    for dy, dx in DIRS:
        ay, ax, by, bx = cy - dy, cx - dx, cy - 2 * dy, cx - 2 * dx
        ok = (ay >= 0) & (ay < H) & (ax >= 0) & (ax < W) & (by >= 0) & (by < H) & (bx >= 0) & (bx < W)
        ok[ok] &= V[ay[ok], ax[ok]] & V[by[ok], bx[ok]]
        if not ok.any(): continue
        qa = Q[:, ay[ok], ax[ok]].T; qb = Q[:, by[ok], bx[ok]].T; d = np.linalg.norm(qa - qb, axis=1); L = st * np.hypot(dy, dx); gd = (d > 0.6 * L) & (d < 1.5 * L)
        idx = np.nonzero(ok)[0][gd]; ps[idx] += (2 * qa - qb)[gd]; nsum[idx] += N[:, ay[ok], ax[ok]].T[gd]; cnt[idx] += 1
    # 2-D support: at least two known nodes among the 8 neighbours (no one-node-wide filaments)
    nb = ndi.uniform_filter(V.astype(np.float32), 3)[cy, cx] * 9
    use = (cnt > tried[cy, cx]) & (nb >= 1.5); tried[cy, cx] = np.maximum(tried[cy, cx], cnt); cand[:] = False
    iy, ix = cy[use], cx[use]
    if not len(iy):
        break
    p = ps[use] / cnt[use, None]; n0 = nsum[use]; n0 /= np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-6)
    ref = np.tile(np.array([1., 0., 0.], np.float32), (len(p), 1)); ref[np.abs(n0[:, 0]) > 0.9] = [0, 0, 1]
    u = np.cross(n0, ref); u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6); v = np.cross(n0, u)
    pts = p[:, None, None, :] + OFFS[None, :, 0, None, None] * u[:, None, None, :] + OFFS[None, :, 1, None, None] * v[:, None, None, :] + ts[None, None, :, None] * n0[:, None, None, :]
    prof, inside = sample(pts); prof = ndi.gaussian_filter1d(prof, 1.0, axis=2)
    # papyrus (>=100) at t, air at t+0.5 ; and air < 92 at +1.5 and +2.5 voxels (>= 2 voxels of air)
    c = (prof[:, :, :-1] >= 100) & (prof[:, :, 1:] < 100)
    for j in (3, 5):
        air = np.zeros_like(c); air[:, :, :-j] = prof[:, :, j:-1] < 92 if j < prof.shape[2] - 1 else False; c &= air
    c &= inside[:, :, :-1]
    tt = ts[:-1] + 0.5 * (prof[:, :, :-1] - 100) / np.maximum(prof[:, :, :-1] - prof[:, :, 1:], 1e-3)
    dd = np.where(c, np.abs(tt), 1e6); j = dd.argmin(2); best = np.take_along_axis(tt, j[:, :, None], 2)[:, :, 0]; found = np.take_along_axis(dd, j[:, :, None], 2)[:, :, 0] <= a.maxsnap
    tc_ = best[:, 0]; agree = found & (np.abs(best - tc_[:, None]) < 2.0); nag = agree.sum(1)
    # local plane through the agreeing profiles -> normal update
    X = np.c_[np.ones(5), OFFS]; coef = np.zeros((len(p), 3), np.float32)
    for k in np.unique(agree, axis=0):
        if k.sum() < 3 or not k[0]: continue
        sel = np.all(agree == k, axis=1); pinv = np.linalg.pinv(X[k]); coef[sel] = best[sel][:, k] @ pinv.T
    nn = n0 - coef[:, 1:2] * u - coef[:, 2:3] * v; nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-6); cosang = (nn * n0).sum(1)
    acc = found[:, 0] & (nag >= 4) & (cosang > cosmax)
    if not acc.any(): break
    py, px = iy[acc], ix[acc]; Q[:, py, px] = (p[acc] + tc_[acc, None] * n0[acc]).T
    bl = 0.5 * n0[acc] + 0.5 * nn[acc]; bl /= np.linalg.norm(bl, axis=1, keepdims=True); N[:, py, px] = bl.T; V[py, px] = True; birth[py, px] = it
    nm = np.zeros((H, W), bool); nm[py, px] = True; cand = neighbours(nm, 2)
    if it % 10 == 0 or it < 5: print('it', it, 'cand', len(iy), 'accepted', int(acc.sum()), 'total new', int((V & ~init).sum()), 'new mm2', round((V & ~init).sum() * (st * 9.362e-3) ** 2, 2), 't', round(time.time() - t0), flush=True)
np.savez_compressed(a.out, Q=Q, N=N.astype(np.float16), valid=V, init=init, birth=birth, step=st, pad=pad)
print('GROW_DONE new nodes', int((V & ~init).sum()), 'new mm2', round((V & ~init).sum() * (st * 9.362e-3) ** 2, 2), 'iterations', it)
