"""h1_holefill_s6.py : edge-of-hole test for sign 6 on X5b (the test h1_holefill.py of fable0358_audit, on the new mesh).
Window y 1940-2700, x 1380-2080 of the chart of X5b.  Every pixel without surface that lies within 70 px of the surface is given a position by membrane (Laplace) interpolation of the
positions of X5b around it (geometry only), normals from the filled, smoothed surface; the CT is rendered there like everywhere (25 planes).  The reader then sees real CT instead of
the void at the holes and beyond the mesh edge.  -> keep/H6_chart.npz, keep/H6_stack.npy (run in the base directory; reader passes: run_h6.sh)"""
import numpy as np, sys, subprocess, os
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
PY = '/people/pommeret/vesuvius/venv-ink-leguin/bin/python'; S = os.path.dirname(os.path.abspath(__file__)); a, b, c, d = 1940, 2700, 1380, 2080
k = np.load('keep/XK_meshchart.npz'); P = k['P'][:, a:b, c:d].astype(np.float64); N = k['N'][:, a:b, c:d].astype(np.float64); v = k['valid'][a:b, c:d]
fill = ~v & (ndi.distance_transform_edt(~v) <= 70); print('pixels filled: %d = %.2f mm2 (holes and a 70-px band beyond the mesh edge)' % (fill.sum(), fill.sum() * 9.362e-3 ** 2))
idx = ndi.distance_transform_edt(~v, return_distances=False, return_indices=True); Pf = P[:, idx[0], idx[1]].copy(); ker = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float) / 4
for i in range(3):
    q = Pf[i]
    for it in range(4000):
        w = ndi.convolve(q, ker, mode='nearest'); q[~v] = w[~v]
    Pf[i] = q
Ps = np.stack([ndi.gaussian_filter(Pf[i], 3.0) for i in range(3)]); Pf[:, fill] = Ps[:, fill]
pr = np.stack([ndi.gaussian_filter(ndi.sobel(x_, axis=0) / 8, 3.0) for x_ in Pf]); pc = np.stack([ndi.gaussian_filter(ndi.sobel(x_, axis=1) / 8, 3.0) for x_ in Pf])
Nn = -np.cross(pc[::-1], pr[::-1], axisa=0, axisb=0, axisc=0)[::-1]; Nn /= np.maximum(np.linalg.norm(Nn, axis=0), 1e-8); Nf = N[:, idx[0], idx[1]]; print('normal of the filled surface vs nearest X5b normal: dot q5/50 %s' % np.percentile((Nn * Nf).sum(0)[fill], [5, 50]).round(3))
bad = (Nn * Nf).sum(0) < 0.5; Nn = np.where(bad[None], Nf, Nn); print('filled pixels whose normal is taken from the nearest pixel of X5b (membrane normal more than 60 degrees away): %.2f mm2' % ((bad & fill).sum() * 9.362e-3 ** 2))
Pout = np.where(v[None], P, Pf); Nout = np.where(v[None], N, Nn); np.savez('keep/H6_chart.npz', P=Pout.astype(np.float32), N=Nout.astype(np.float32), valid=v | fill, fill=fill, x5bvalid=v)
subprocess.run([PY, S + '/render_par.py', 'keep/H6_chart.npz', 'keep/H6_stack.npy', '--half', '12', '--proc', '6'], check=True, stdout=subprocess.DEVNULL)
st = np.load('keep/H6_stack.npy', mmap_mode='r+'); vv = v | fill
for i in range(st.shape[0]):
    q = np.array(st[i]); q[~vv] = 0; q[(q == 0) & vv] = 1; st[i] = q
st.flush(); X = np.load('keep/XK_stack.npy', mmap_mode='r'); print('filled stack = stack of X5b on the pixels of X5b: %.5f' % (np.asarray(st)[:, v] == np.asarray(X[:, a:b, c:d])[:, v]).mean())
