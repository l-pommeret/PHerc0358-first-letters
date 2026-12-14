import numpy as np, sys
sys.dont_write_bytecode = True
g = np.load('/dev/shm/pommeret_fable0358_2/Bp_thick_geom.npz'); P = g['P'][:, ::8, ::8].astype(np.float64); v = g['valid'][::8, ::8]; N = g['N'][:, ::8, ::8].astype(np.float64)
pts = P[:, v].T; c = pts.mean(0); u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
print('centre zyx', c, 'sing', s / np.sqrt(len(pts)))
n = vt[2]; r = (pts - c) @ n
print('plane normal zyx', n, 'resid pct', np.percentile(r, [0, 1, 5, 25, 50, 75, 95, 99, 100]))
print('mean mesh normal', N[:, v].mean(1))
# in-plane axes: project image row/col directions
yy, xx = np.nonzero(v); 
A = np.c_[np.ones(len(yy)), yy * 8, xx * 8]
for i, nm in enumerate('zyx'):
    co = np.linalg.lstsq(A, pts[:, i], rcond=None)[0]; print(nm, 'affine coeffs (const, per-row, per-col)', co)
# quadratic fit of height over in-plane coordinates
e1, e2 = vt[0], vt[1]; a = (pts - c) @ e1; b = (pts - c) @ e2
Q = np.c_[np.ones(len(a)), a, b, a * a, a * b, b * b]; co = np.linalg.lstsq(Q, r, rcond=None)[0]; rq = r - Q @ co
print('quadratic resid pct', np.percentile(rq, [0, 1, 5, 50, 95, 99, 100]))
