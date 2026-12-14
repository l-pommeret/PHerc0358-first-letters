"""limbgeom.py SURF_geom.npz META.npz FRAME.npz OUT_geom.npz : 3-D position field Q (zyx) of a limb surface given as heights (stack index k <-> a = a_hi - k)
over the (c, b) chart ; columns flipped (b decreasing to the right) so that the view from the air side (+a) is not mirrored."""
import sys, numpy as np
sys.dont_write_bytecode = True
g = np.load(sys.argv[1]); m = np.load(sys.argv[2]); f = np.load(sys.argv[3]); A0, A1, B0, B1, C0, C1 = map(int, m['box']); ahi = int(m['a_hi'])
hs = g['hs'][:, ::-1].astype(np.float32); valid = g['valid'][:, ::-1]; sup = g['support'][:, ::-1]; H, W = hs.shape
c = (np.arange(H) + C0).astype(np.float32)[:, None]; b = (B0 + (W - 1 - np.arange(W))).astype(np.float32)[None, :]; a = ahi - hs
o, tr, tc, n = [f[k].astype(np.float32) for k in ('o', 'tr', 'tc', 'n')]
Q = o[:, None, None] + c[None] * tc[:, None, None] + a[None] * tr[:, None, None] + b[None] * n[:, None, None]
da_dc = np.gradient(a, axis=0); da_db = -np.gradient(a, axis=1)          # a = f(c, b) ; outward (air, +a side) normal ~ tr - f_c tc - f_b n
N = tr[:, None, None] - da_dc[None] * tc[:, None, None] - da_db[None] * n[:, None, None]; N /= np.linalg.norm(N, axis=0, keepdims=True)
np.savez_compressed(sys.argv[4], Q=Q.astype(np.float32), N=N.astype(np.float16), valid=valid, support=sup, hs=hs)
print('limb geom', Q.shape, 'valid mm2', valid.sum() * 9.362e-3 ** 2, 'support mm2', sup.sum() * 9.362e-3 ** 2)
