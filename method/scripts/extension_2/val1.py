"""val1.py : known-ground test of the slope-following horizon. Slab around a PERTURBED copy of X5b in a window ; the truth is X5b itself."""
import sys; sys.dont_write_bytecode = True
from pile import *
y0, y1, x0, x1 = 400, 2600, 2000, 4400; half = 48
g = np.load(f'{T0}/keep/XK_meshchart.npz'); P = g['P'][:, y0:y1, x0:x1].astype(np.float32); N = g['N'][:, y0:y1, x0:x1].astype(np.float32); V = g['valid'][y0:y1, x0:x1]
rng = np.random.default_rng(5); a = ndi.gaussian_filter(rng.standard_normal(V.shape).astype(np.float32), 150); a *= 6.0 / a.std()      # smooth offset field, sd 6 voxels
print('offset field sd %.1f min %.1f max %.1f' % (a.std(), a.min(), a.max()))
Pg = P + a[None] * N
t = time.time(); slab = render_slab(Pg, N, V, half); print('slab', slab.shape, '%.0fs' % (time.time() - t), flush=True)
np.save(f'{T0}/keep/val1_slab.npy', slab); np.savez(f'{T0}/keep/val1_meta.npz', a=a, V=V, win=np.array([y0, y1, x0, x1]))
