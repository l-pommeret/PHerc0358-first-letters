"""relief.py STACK.npy OUT_PREFIX [centre=12] : micro-topography of the air->papyrus interface of a re-centred surface stack.
h = sub-voxel depth of the first air->papyrus crossing near the centre plane (positive = deeper into the papyrus);
relief = -(h - smooth(h)) so that positive = material standing ABOVE the local surface. CT only, no ink map."""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
st = np.load(sys.argv[1], mmap_mode='r'); out = sys.argv[2]; C = int(sys.argv[3]) if len(sys.argv) > 3 else 12
D, H, W = st.shape; valid = np.asarray(st[C]) > 0
T = 100.0; lo, hi = C - 7, C + 7
G = np.stack([ndi.gaussian_filter(np.asarray(st[k]).astype(np.float32), 0.7) for k in range(lo, hi + 1)])
best = np.full((H, W), np.nan, np.float32); bd = np.full((H, W), np.inf, np.float32)
for i in range(1, G.shape[0]):
    a, b = G[i - 1], G[i]; c = (a < T) & (b >= T)
    sub = (lo + i - 1) + np.clip((T - a) / np.maximum(b - a, 1e-3), 0, 1) - C
    d = np.abs(sub); upd = c & (d < bd); best[upd] = sub[upd]; bd[upd] = d[upd]
found = np.isfinite(best) & valid
def nconv(h, m, s):
    return ndi.gaussian_filter(np.where(m, h, 0).astype(np.float32), s) / np.maximum(ndi.gaussian_filter(m.astype(np.float32), s), 1e-4)
hm = np.where(found, best, 0)
out_d = {}
for s in (6, 12, 25):
    sm = nconv(hm, found, s); r = np.where(found, sm - best, 0).astype(np.float32); out_d[f'relief{s}'] = r.astype(np.float16)
np.savez_compressed(out + '_relief.npz', h=best.astype(np.float16), found=found, valid=valid, **out_d)
print('found frac of valid', float(found[valid].mean()), 'h quantiles', np.nanpercentile(best[found], [1, 5, 50, 95, 99]))
