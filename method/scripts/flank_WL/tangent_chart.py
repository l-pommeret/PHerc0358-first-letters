"""tangent_chart.py WL_geom.npz OUT_chart.npz yc,xc half : planar chart tangent to the surface at chart pixel (yc, xc) : P = P0 + u ex + v ey (ex, ey = orthonormalised
local dQ/dx, dQ/dy of the flattened chart ; no flattening involved), N = local air-side normal. Tests that a mark does not depend on the flattening chain."""
import sys, numpy as np
sys.dont_write_bytecode = True
g = np.load(sys.argv[1]); Q = g['Q'].astype(np.float64); Nn = g['N'].astype(np.float64); yc, xc = map(int, sys.argv[3].split(',')); h = int(sys.argv[4]); d = 60
ex = Q[:, yc, xc + d] - Q[:, yc, xc - d]; ex /= np.linalg.norm(ex); ey = Q[:, yc + d, xc] - Q[:, yc - d, xc]; ey -= (ey @ ex) * ex; ey /= np.linalg.norm(ey)
n = np.mean(Nn[:, yc - d:yc + d, xc - d:xc + d].reshape(3, -1), axis=1); n -= (n @ ex) * ex + (n @ ey) * ey; n /= np.linalg.norm(n); P0 = Q[:, yc, xc]
u, v = np.meshgrid(np.arange(-h, h + 1, dtype=np.float64), np.arange(-h, h + 1, dtype=np.float64), indexing='xy')
P = P0[:, None, None] + u[None] * ex[:, None, None] + v[None] * ey[:, None, None]; N = np.broadcast_to(n[:, None, None], P.shape).copy()
# deviation of the true surface from the tangent plane (voxels), for information
sub = Q[:, yc - h:yc + h + 1, xc - h:xc + h + 1] - P0[:, None, None]; dev = np.tensordot(n, sub, axes=1); val = g['valid'][yc - h:yc + h + 1, xc - h:xc + h + 1]
print('tangent chart at', (yc, xc), 'deviation of the surface from the plane, pct 5/50/95 :', np.percentile(dev[val], [5, 50, 95]).round(1))
np.savez_compressed(sys.argv[2], P=P.astype(np.float32), N=N.astype(np.float16), valid=np.ones(P.shape[1:], bool), dev=dev.astype(np.float32))
