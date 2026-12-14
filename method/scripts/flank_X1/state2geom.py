"""state2geom.py STATE.npz FRAME.npz OUT_geom.npz [margin=64] : smooth 3-D position field Q (zyx) of the limb surface a = A(c, b) ; columns flipped
(b decreasing to the right) so that the view from the air side (+a) is not mirrored. Holes and a margin are filled by normalised convolution."""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
s = np.load(sys.argv[1]); f = np.load(sys.argv[2]); margin = int(sys.argv[4]) if len(sys.argv) > 4 else 64
A = s['A']; S = s['S']; cls = s['cls']; c0, c1, b0, b1 = map(int, s['grid'])
ys, xs = np.nonzero(S); y0, y1, x0, x1 = max(ys.min() - margin, 0), min(ys.max() + margin + 1, A.shape[0]), max(xs.min() - margin, 0), min(xs.max() + margin + 1, A.shape[1])
A = A[y0:y1, x0:x1]; S = S[y0:y1, x0:x1]; cls = cls[y0:y1, x0:x1]; c0 += y0; b0 += x0
def nconv(h, m, sig):
    a_ = ndi.gaussian_filter(np.where(m, h, 0).astype(np.float32), sig); b_ = ndi.gaussian_filter(m.astype(np.float32), sig); return a_ / np.maximum(b_, 1e-6), b_
hm = np.where(S, ndi.median_filter(np.where(S, A, 0), 3), np.nan); hm = np.where(S & (np.abs(hm - A) < 2), hm, A)
h4, w4 = nconv(hm, S, 4.0); h16, w16 = nconv(hm, S, 16.0); h48, w48 = nconv(hm, S, 48.0)
hs = np.where(w4 > 0.3, h4, np.where(w16 > 0.05, h16, h48)); hs2 = ndi.gaussian_filter(hs, 3.0); hs = np.where(w4 > 0.6, hs, hs2).astype(np.float32)
dist = ndi.distance_transform_edt(~S); valid = dist <= margin
hs = hs[:, ::-1]; valid = valid[:, ::-1]; S = S[:, ::-1]; cls = cls[:, ::-1]; H, W = hs.shape
c = (np.arange(H) + c0).astype(np.float32)[:, None]; b = (b0 + (W - 1 - np.arange(W))).astype(np.float32)[None, :]
o, tr, tc, n = [f[k].astype(np.float32) for k in ('o', 'tr', 'tc', 'n')]
Q = o[:, None, None] + c[None] * tc[:, None, None] + hs[None] * tr[:, None, None] + b[None] * n[:, None, None]
da_dc = np.gradient(hs, axis=0); da_db = -np.gradient(hs, axis=1)
N = tr[:, None, None] - da_dc[None] * tc[:, None, None] - da_db[None] * n[:, None, None]; N /= np.linalg.norm(N, axis=0, keepdims=True)
np.savez_compressed(sys.argv[3], Q=Q.astype(np.float32), N=N.astype(np.float16), valid=valid, support=S, cls=cls, hs=hs, origin=np.array([c0, b0]))
print('geom', Q.shape, 'valid mm2 (chart px)', valid.sum() * 9.362e-3 ** 2, 'support', S.sum() * 9.362e-3 ** 2, 'c0 b0', c0, b0)
