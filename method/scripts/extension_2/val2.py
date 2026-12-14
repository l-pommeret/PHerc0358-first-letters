"""val2.py SEEDEXPR : known-ground test of follow(). Seed = X5b where SEEDEXPR (chart coordinates yy, xx) ; truth = X5b elsewhere."""
import sys; sys.dont_write_bytecode = True
from pile import *
slab = np.load(f'{T0}/keep/val1_slab.npy', mmap_mode='r'); m = np.load(f'{T0}/keep/val1_meta.npz'); a = m['a']; V = m['V']; half = 48; CS = 4; y0, y1, x0, x1 = m['win']
D, H, W = slab.shape; truth = (half + a)[::ST, ::ST].astype(np.float32); Vn = V[::ST, ::ST] & (np.asarray(slab[half]) > 0)
f = np.load(f'{T0}/keep/val1_feat.npz'); ty, tx, E, X, C = f['ty'], f['tx'], f['E'], f['X'], f['C']
yy, xx = np.meshgrid(np.arange(H) * ST + y0, np.arange(W) * ST + x0, indexing='ij'); seedn = Vn & eval(sys.argv[1]); tag = sys.argv[2]
kw = eval('dict(' + (sys.argv[3] if len(sys.argv) > 3 else '') + ')')
t = time.time(); hfin, cls, rnd = follow(X, C, ty, tx, E, Vn, np.where(seedn, truth, np.nan), CS=CS, verbose=False, **kw); print('follow %.0fs' % (time.time() - t))
ev = Vn & ~seedn & (cls > 0); e = hfin - truth
xt = nearest_cand(X, C, truth, 1); expo = np.abs(xt - truth) < 1.5
st = lambda s: '%.1f mm2 : <2 %.1f%% ; 2-5 %.1f%% ; >5 above %.1f%% below %.1f%%' % (s.sum() * 4 * MM2, 100 * (np.abs(e[s]) < 2).mean(), 100 * ((np.abs(e[s]) >= 2) & (np.abs(e[s]) <= 5)).mean(), 100 * (e[s] < -5).mean(), 100 * (e[s] > 5).mean()) if s.sum() else 'none'
print(tag, 'ALL', st(ev)); print('  truth exposed    ', st(ev & expo)); print('  truth not exposed', st(ev & ~expo))
print('  locked air face  ', st(ev & (cls == 2))); print('  locked joint     ', st(ev & (cls == 3))); print('  slope horizon    ', st(ev & (cls == 4)))
lk = (cls == 2) | (cls == 3); gr = gap_reach(lk, seedn)
for w in (0, 10, 20, 40, 60, 100, 150, 200, 300, 9999):
    s = ev & lk & (gr <= w); print('  locked, reached through gaps <= %4d px :' % w, st(s))
np.savez(f'{T0}/keep/val2_{tag}.npz', hfin=hfin, cls=cls, rnd=rnd, gr=gr)
import cv2
img = np.full((H, W, 3), 90, np.uint8); ee = np.clip(e, -8, 8) / 8
img[..., 0] = np.where(ev, np.clip(255 * (1 - np.maximum(ee, 0)), 0, 255), 90); img[..., 2] = np.where(ev, np.clip(255 * (1 + np.minimum(ee, 0)), 0, 255), 90); img[..., 1] = np.where(ev, np.clip(255 * (1 - np.abs(ee)), 0, 255), 90); img[seedn] = (200, 255, 200)
img[ev & (cls == 4)] = (img[ev & (cls == 4)] * 0.7).astype(np.uint8); img[ev & (cls == 3)] = (img[ev & (cls == 3)] * 0.88).astype(np.uint8)
cv2.imwrite(f'{T0}/keep/val2_{tag}_err.png', img)
