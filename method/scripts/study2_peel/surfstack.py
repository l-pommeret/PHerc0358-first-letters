"""surfstack.py THICK.npy LAYERS.npz PEEL.npz SURF_ID OUT_PREFIX [--half 12] [--sig 4] [--margin 64]
Full-resolution height map of one peeled surface, smooth extension over its holes/margin, and a stack re-centred on it
(plane `half` = air->papyrus interface of that surface, index increasing into the papyrus)."""
import sys, os, argparse, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
ap = argparse.ArgumentParser(); ap.add_argument('thick'); ap.add_argument('layers'); ap.add_argument('peel'); ap.add_argument('sid'); ap.add_argument('out')
ap.add_argument('--half', type=int, default=12); ap.add_argument('--sig', type=float, default=4.0); ap.add_argument('--margin', type=int, default=64)
a = ap.parse_args()
st = np.load(a.thick, mmap_mode='r'); D, H, W = st.shape; valid0 = np.asarray(st[D // 2]) > 0
peel = np.load(a.peel); s = int(peel['stride'])
ids = [int(v) for v in a.sid.split('+')]
hh = np.full(peel['heights'].shape[1:], np.nan, np.float32)
for i in ids:
    h1 = peel['heights'][i - 1].astype(np.float32); f = np.isfinite(h1) & ~np.isfinite(hh); hh[f] = h1[f]
# upsample (nearest on support, then snap to full-res crossings)
hf = np.repeat(np.repeat(hh, s, 0), s, 1)[:H, :W]
z = np.load(a.layers); k = z['sub'].astype(np.float32); y = z['y'].astype(np.int64); x = z['x'].astype(np.int64)
pix = y * W + x; order = np.lexsort((k, pix)); pix = pix[order]; k = k[order]
first = np.r_[True, pix[1:] != pix[:-1]]; start = np.nonzero(first)[0]; rank = np.arange(len(pix)) - np.repeat(start, np.diff(np.r_[start, len(pix)]))
K = int(rank.max()) + 1; X = np.full((H * W, K), np.nan, np.float32); X[pix, rank] = k; del pix, k, rank, order
# fill small gaps of hf laterally (3 px) so stride holes get a prior
m = np.isfinite(hf); prior = np.where(m, hf, 0); w = m.astype(np.float32)
pr = ndi.uniform_filter(prior, 5) / np.maximum(ndi.uniform_filter(w, 5), 1e-6); near = ndi.uniform_filter(w, 5) > 0.15
d = np.abs(X - pr.reshape(-1)[:, None]); d[np.isnan(d)] = 1e9; j = d.argmin(1); dm = d[np.arange(H * W), j]
hfull = X[np.arange(H * W), j].reshape(H, W); S = (dm.reshape(H, W) <= 1.5) & near & valid0
hfull[~S] = np.nan; del X, d
print('support px', int(S.sum()), 'area mm2', round(S.sum() * 9.362e-3 ** 2, 1), flush=True)
def nconv(h, m, sig):
    a_ = ndi.gaussian_filter(np.where(m, h, 0).astype(np.float32), sig); b_ = ndi.gaussian_filter(m.astype(np.float32), sig)
    return a_ / np.maximum(b_, 1e-6), b_
hm = np.where(S, ndi.median_filter(np.where(S, hfull, pr), 3), np.nan)
h4, w4 = nconv(hm, S, a.sig); h16, w16 = nconv(hm, S, 16.0); h48, w48 = nconv(hm, S, 48.0)
hs = np.where(w4 > 0.3, h4, np.where(w16 > 0.05, h16, h48))
# blend to avoid steps: smooth the composite lightly outside the support
hs2 = ndi.gaussian_filter(hs, 3.0); hs = np.where(w4 > 0.6, hs, hs2)
dist = ndi.distance_transform_edt(~S)
valid = (dist <= a.margin) & valid0
half = a.half; out = np.zeros((2 * half + 1, H, W), np.uint8)
stA = np.asarray(st)
for jj in range(-half, half + 1):
    pos = np.clip(hs + jj, 0, D - 1.001); k0 = np.floor(pos).astype(np.int64); fr = (pos - k0).astype(np.float32)
    v0 = np.take_along_axis(stA, k0[None], 0)[0].astype(np.float32); v1 = np.take_along_axis(stA, (k0 + 1)[None], 0)[0].astype(np.float32)
    out[jj + half] = np.clip(v0 * (1 - fr) + v1 * fr + 0.5, 1, 255).astype(np.uint8)
out[:, ~valid] = 0
np.save(a.out + '_stack.npy', out)
np.savez_compressed(a.out + '_geom.npz', hs=hs.astype(np.float32), support=S, valid=valid, hraw=hfull.astype(np.float16), dist=dist.astype(np.float32))
print('saved', a.out, 'valid px', int(valid.sum()), 'h range', float(np.nanmin(hs[valid])), float(np.nanmax(hs[valid])), flush=True)
