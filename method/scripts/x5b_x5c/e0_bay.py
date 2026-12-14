"""e0_bay.py : chart of X5 EXTENDED into the bay without surface left of sign 6 (zone hole of 1.55 mm2, open to the left) and into the small holes of the window.
Window y 2180-2720, x 1300-1760.  Inside the window, pixels without surface that lie within the convex gap between the banks (y 2290-2580, x >= 1380) are given
positions by a membrane (Laplace) interpolation of the X5 positions around them; normals = normals of the filled, smoothed surface.  Only geometry; no CT, no ink.
-> keep/E_chart.npz (P, N, valid = pixels to render: the filled pixels and a collar of 40 px of X5), fill mask."""
import numpy as np, sys
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
g = np.load('keep/A_chart.npz'); Y0, Y1, X0, X1 = 2180, 2720, 1300, 1760
P = g['P'][:, Y0:Y1, X0:X1].astype(np.float64); N = g['N'][:, Y0:Y1, X0:X1].astype(np.float64); v = g['valid'][Y0:Y1, X0:X1]
yy, xx = np.mgrid[Y0:Y1, X0:X1]; fill = ~v & (yy >= 2290) & (yy < 2585) & (xx >= 1380)
lab, n = ndi.label(~v); small = np.zeros_like(v)
for i, sl in enumerate(ndi.find_objects(lab)):
    m = lab[sl] == i + 1
    if m.sum() < 4000: small[sl] |= m
fill |= small; print('pixels to fill: %d = %.2f mm2' % (fill.sum(), fill.sum() * 9.362e-3 ** 2))
known = v.copy(); idx = ndi.distance_transform_edt(~known, return_distances=False, return_indices=True); Pf = P[:, idx[0], idx[1]].copy()
# membrane interpolation (Jacobi with multi-scale initialisation = nearest-neighbour start, 4000 sweeps), the far left edge of the window is left free (Neumann)
k = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float) / 4
for c in range(3):
    a = Pf[c]
    for it in range(6000):
        b = ndi.convolve(a, k, mode='nearest'); a[~known] = b[~known]
    Pf[c] = a
Ps = np.stack([ndi.gaussian_filter(Pf[c], 3.0) for c in range(3)]); Pf[:, fill] = Ps[:, fill]
pr = np.stack([ndi.gaussian_filter(ndi.sobel(x_, axis=0) / 8, 3.0) for x_ in Pf]); pc = np.stack([ndi.gaussian_filter(ndi.sobel(x_, axis=1) / 8, 3.0) for x_ in Pf])
Nn = -np.cross(pc[::-1], pr[::-1], axisa=0, axisb=0, axisc=0)[::-1]; Nn /= np.maximum(np.linalg.norm(Nn, axis=0), 1e-8)
Nf = N[:, idx[0], idx[1]]; sgn = np.sign((Nn * Nf).sum(0)); print('normal of the filled surface vs nearest X5 normal: dot median %.3f, min %.3f' % (np.median((Nn * Nf).sum(0)[fill]), (Nn * Nf).sum(0)[fill].min()))
Nout = np.where(v[None], N, Nn); Pout = np.where(v[None], P, Pf)
ex = np.linalg.norm(np.diff(Pout, axis=2), axis=0)[fill[:, 1:]]; ey = np.linalg.norm(np.diff(Pout, axis=1), axis=0)[fill[1:]]; print('step between neighbouring filled pixels (voxels): along x q5/50/95 %s ; along y %s' % (np.percentile(ex, [5, 50, 95]).round(2), np.percentile(ey, [5, 50, 95]).round(2)))
rend = fill | (ndi.binary_dilation(fill, iterations=40) & v)
np.savez('keep/E_chart.npz', P=Pout.astype(np.float32), N=Nout.astype(np.float32), valid=rend, fill=fill, x5valid=v, win=np.array([Y0, Y1, X0, X1]))
