"""offmap.py STATE.npz OUT.jpg [REF] : map (on the canvas of STATE) of the signed offset of the followed surface to the reference surface (X5b by default):
white = within 2 voxels, blue = followed face above the reference (air side), red = below ; grey = no reference facing ; black outline = joint nodes."""
from lib import *
import cv2
from scipy.spatial import cKDTree
s = np.load(sys.argv[1]); P = s['P']; S = s['S']; it = s['it']; cls = s['cls']; H, W = S.shape
r = np.load(sys.argv[3] if len(sys.argv) > 3 else f'{T0}/keep/XK_meshchart.npz')
if 'valid' in r.files: RV = r['valid']; RN = r['N']
ys, xs = np.nonzero(RV[::2, ::2]); rp = r['P'][:, ::2, ::2][:, ys, xs].T.astype(np.float32); rn = RN[:, ::2, ::2][:, ys, xs].T.astype(np.float32); tree = cKDTree(rp)
yq, xq = np.nonzero(S[::2, ::2]); q = P[:, ::2, ::2][:, yq, xq].T.astype(np.float32); d, i = tree.query(q, k=1, distance_upper_bound=40.0, workers=8); ok = np.isfinite(d)
dn = np.full(len(q), np.nan, np.float32); v = q[ok] - rp[i[ok]]; t = np.sum(v * rn[i[ok]], axis=1); lat = np.sqrt(np.maximum(np.sum(v * v, axis=1) - t * t, 0)); t[lat >= 3] = np.nan; dn[ok] = t
M = np.full((H // 2 + 1, W // 2 + 1), np.nan, np.float32); M[yq, xq] = dn; img = np.full(M.shape + (3,), 110, np.uint8); known = np.zeros(M.shape, bool); known[yq, xq] = True
img[known] = (170, 170, 170); f = np.isfinite(M); c = np.clip(M / 15, -1, 1)
col = np.zeros(M.shape + (3,), np.float32); col[..., 0] = np.where(c > 0, 255, 255 * (1 + c)); col[..., 2] = np.where(c < 0, 255, 255 * (1 - c)); col[..., 1] = 255 * (1 - np.abs(c))   # BGR: above -> blue, below -> red
img[f] = col[f].astype(np.uint8); seed = np.zeros(M.shape, bool); seed[yq, xq] = it[::2, ::2][yq, xq] == 0; ed = seed & ~ndi.binary_erosion(seed); img[ed] = (0, 160, 0)
np.save(sys.argv[2].replace('.jpg', '_dn.npy'), M); cv2.imwrite(sys.argv[2], img, [cv2.IMWRITE_JPEG_QUALITY, 88]); print('offmap', img.shape, 'win', s['win'])
