"""wall_ref2.py TRACES.npz KEY OUT.npz v0,v1 smin [umax] [vc] : (vc = v of the traced section, default 0) like wall_ref1.py, but the traced section curve is first prolonged to the RIGHT with the
trace of the F1 chart itself in the same section (from s = smin up to the start of the tracking), so that one extruded reference chart covers a whole
row band: flat part of F1, fold, wall. Reference only (the face is re-extracted by peeling)."""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
T_ = '/dev/shm/pommeret_fable0358_3/'
z = np.load(sys.argv[1]); key = sys.argv[2]; out = sys.argv[3]; v0, v1 = map(int, sys.argv[4].split(',')); smin = float(sys.argv[5]); umax = int(sys.argv[6]) if len(sys.argv) > 6 else 10**9; vc = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
pts = z[key]; s0 = float(z['s0']); t0 = float(z['t0']); p0, d, n, c = (z[k].astype(np.float64) for k in ('p0', 'd', 'n', 'c'))
last = np.nonzero(pts[:, 2] > 0)[0][-1]; pts = pts[:last + 1]
xs = ndi.gaussian_filter1d(pts[:, 0], 8, mode='nearest') + s0; ts = ndi.gaussian_filter1d(pts[:, 1], 8, mode='nearest') + t0
Q = np.load(T_ + 'F1_Q.npy', mmap_mode='r'); Sup = np.load(T_ + 'F1_support.npy'); ys_, xs_ = np.nonzero(Sup[::2, ::2]); ys_ = ys_ * 2; xs_ = xs_ * 2
rel = np.asarray(Q)[:, ys_, xs_].astype(np.float64) - p0[:, None]; fs = d @ rel; ft = -(n @ rel); fv = c @ rel; m = np.abs(fv - vc) < 2.5; a = fs[m]; b = ft[m]
grid = np.arange(smin, xs[0], 4.0); tm = np.full(len(grid), np.nan)
for i, gq in enumerate(grid):
    k = np.abs(a - gq) < 4
    if k.sum() >= 2: tm[i] = np.median(b[k])
ok = np.isfinite(tm); tm = np.interp(grid, grid[ok], tm[ok]); tm = ndi.gaussian_filter1d(tm, 4, mode='nearest')
# blend the last 40 px into the tracked curve start
w = np.clip((grid - (xs[0] - 160)) / 160, 0, 1); tm = (1 - w) * tm + w * (ts[0] + (grid - xs[0]) * (ts[10] - ts[0]) / max(xs[10] - xs[0], 1e-6))
cs = np.r_[grid, xs]; ct_ = np.r_[tm, ts]; L = np.r_[0, np.cumsum(np.hypot(np.diff(cs), np.diff(ct_)))]; u = np.arange(0, min(L[-1], umax)); S = np.interp(u, L, cs); Tt = np.interp(u, L, ct_)
tx = np.gradient(S); ty = np.gradient(Tt); nr = np.hypot(tx, ty); tx /= nr; ty /= nr; ax_, ay_ = ty, -tx
rows = np.arange(v0, v1, dtype=np.float64); H, W = len(rows), len(u)
P = p0[:, None, None] + c[:, None, None] * rows[None, :, None] + (d[:, None] * S[None] - n[:, None] * Tt[None])[:, None, :] + np.zeros((3, H, W))
N3 = (d[:, None] * ax_[None] - n[:, None] * ay_[None])[:, None, :] + np.zeros((3, H, W))
np.savez_compressed(out, P=P[:, :, ::-1].astype(np.float32), N=N3[:, :, ::-1].astype(np.float16), valid=np.ones((H, W), bool), v0=v0, v1=v1, u_len=W, curve_s=S, curve_t=Tt, p0=p0, d=d, n=n, c=c)
print('chart', (H, W), 'F1 part from s', smin, 'to', round(float(xs[0]), 1), '(', int(ok.sum()), 'of', len(grid), 'bins with F1 points ) ; total length', W)
