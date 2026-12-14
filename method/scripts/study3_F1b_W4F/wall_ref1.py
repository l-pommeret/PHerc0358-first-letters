"""wall_ref1.py TRACES.npz KEY OUT.npz v0,v1 [umax] : reference chart = ONE traced section curve (wall_trace.py) extruded along c over v0..v1.
Columns are arc length, flipped (image left = far end of the wall; right = flat part of F1), rows = v. Reference only: the face is re-extracted
by peeling in a thick slab around it."""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
z = np.load(sys.argv[1]); key = sys.argv[2]; out = sys.argv[3]; v0, v1 = map(int, sys.argv[4].split(',')); umax = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9
pts = z[key]; s0 = float(z['s0']); t0 = float(z['t0']); p0, d, n, c = (z[k].astype(np.float64) for k in ('p0', 'd', 'n', 'c'))
last = np.nonzero(pts[:, 2] > 0)[0][-1]; pts = pts[:last + 1]
xs = ndi.gaussian_filter1d(pts[:, 0], 8, mode='nearest') + s0; ts = ndi.gaussian_filter1d(pts[:, 1], 8, mode='nearest') + t0
L = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(ts)))]; u = np.arange(0, min(L[-1], umax)); S = np.interp(u, L, xs); Tt = np.interp(u, L, ts)
tx = np.gradient(S); ty = np.gradient(Tt); nr = np.hypot(tx, ty); tx /= nr; ty /= nr; ax_, ay_ = ty, -tx
rows = np.arange(v0, v1, dtype=np.float64); H, W = len(rows), len(u)
P = p0[:, None, None] + c[:, None, None] * rows[None, :, None] + (d[:, None] * S[None] - n[:, None] * Tt[None])[:, None, :] + np.zeros((3, H, W))
N3 = (d[:, None] * ax_[None] - n[:, None] * ay_[None])[:, None, :] + np.zeros((3, H, W))
P = P[:, :, ::-1]; N3 = N3[:, :, ::-1]
np.savez_compressed(out, P=P.astype(np.float32), N=N3.astype(np.float16), valid=np.ones((H, W), bool), v0=v0, v1=v1, u_len=W, curve_s=S, curve_t=Tt, p0=p0, d=d, n=n, c=c)
print('chart', P.shape, 'curve start (s,t)', S[0].round(1), Tt[0].round(1), 'end', S[-1].round(1), Tt[-1].round(1), 'length', W)
