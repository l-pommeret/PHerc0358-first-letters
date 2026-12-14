"""viewstate.py STATE.npz OUTPREFIX [col:X ...] [row:Y ...] : class map of a grow state + plane CT sections along canvas columns / rows (canvas coordinates),
with the followed surface drawn (yellow = old chart, green = air crossing, red = joint)."""
from lib import *
import cv2
s = np.load(sys.argv[1]); pref = sys.argv[2]; P = s['P']; S = s['S']; cls = s['cls']; it = s['it']; win = s['win']; H, W = S.shape
img = np.full((H, W, 3), 90, np.uint8); img[S & (cls == 0)] = (200, 200, 200); img[S & (cls == 1)] = (60, 200, 60); img[S & (cls == 2)] = (60, 60, 230)
itn = it.astype(np.float32); m = S & (it > 0)
for k in range(1, int(it.max()) + 1, 2):
    e = (it == k) & S; ed = e & ~ndi.binary_erosion(e); img[ed] = (0, 0, 0)
cv2.imwrite(pref + '_cls.jpg', img[::2, ::2], [cv2.IMWRITE_JPEG_QUALITY, 85])
print('state', S.shape, 'win', win, 'old %.1f air %.1f joint %.1f mm2' % tuple((S & (cls == c)).sum() * MM2 for c in (0, 1, 2)))
f = S
for spec in sys.argv[3:]:
    kind, pos = spec.split(':'); pos = int(pos)
    line = P[:, :, pos] if kind == 'col' else P[:, pos, :]; m = np.isfinite(line[0])
    if m.sum() < 20: print('empty', spec); continue
    pp = line[:, m]; c = pp.mean(1); uu, sv, vt = np.linalg.svd((pp - c[:, None]).T, full_matrices=False); u = vt[0]
    if u @ (pp[:, -1] - pp[:, 0]) < 0: u = -u
    # normal: second direction of the cross product with neighbouring line
    nb_ = P[:, :, min(pos + 8, W - 1)] if kind == 'col' else P[:, min(pos + 8, H - 1), :]; d2 = np.nanmean(nb_ - line, axis=1); nrm = np.cross(u, d2); nrm /= np.linalg.norm(nrm); nrm *= float(s['sgn']) * (1 if kind == 'col' else -1)
    v = -nrm
    t = (pp - c[:, None]).T @ u; w = (pp - c[:, None]).T @ v; ext = 250; halfv = int(max(300, np.abs(w).max() + 150))
    O = c + (t.min() - ext) * u - halfv * v; nu = int(t.max() - t.min() + 2 * ext); nv = 2 * halfv
    im = plane_section(O, u, v, nu, nv); rgb = cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    n = np.cross(u, v); n /= np.linalg.norm(n); ys, xs = np.nonzero(S); q = P[:, ys, xs] - O[:, None]; dd = n @ q; mm = np.abs(dd) < 1.0
    a = (v @ q[:, mm]).astype(int); b = (u @ q[:, mm]).astype(int); cc = cls[ys[mm], xs[mm]]; ok = (a >= 0) & (a < nv) & (b >= 0) & (b < nu)
    col = np.array([(0, 255, 255), (0, 255, 0), (0, 0, 255)], np.uint8); rgb[a[ok], b[ok]] = col[cc[ok]]
    cv2.imwrite(f'{pref}_{kind}{pos}.png', rgb); print(spec, rgb.shape)
