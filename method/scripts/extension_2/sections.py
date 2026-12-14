"""sections.py OUT.jpg TAG kind:pos[:a:b] ... : plane CT sections along a canvas column (col:X) or row (row:Y) of a production window (chart coordinates of X5b),
with the followed surface drawn on the CT: yellow = X5b, green = added and linked to X5b without tear, orange = added, not linked.  Air side up.
Optional a:b = range along the line (chart px) used to define the plane and the crop."""
from lib import *
import cv2
out, tag = sys.argv[1], sys.argv[2]; s = np.load(f'{T0}/states/{tag}_last.npz'); P = s['P']; S = s['S']; it = s['it']; win = s['win']; lk = np.load(f'{T0}/keep/{tag}_cert.npz')['linked']; H, W = S.shape; sgn = float(s['sgn'])
stat = np.zeros((H, W), np.uint8); stat[S & (it == 0)] = 1; stat[S & (it > 0) & lk] = 2; stat[S & (it > 0) & ~lk] = 3; ims = []
for spec in sys.argv[3:]:
    f = spec.split(':'); kind = f[0]; pos = int(f[1]); a = int(f[2]) if len(f) > 2 else None; b = int(f[3]) if len(f) > 3 else None
    if kind == 'col': j = pos - win[2]; line = P[:, :, j].copy(); nbr = P[:, :, min(j + 8, W - 1)]; o = win[0]
    else: i = pos - win[0]; line = P[:, i, :].copy(); nbr = P[:, min(i + 8, H - 1), :]; o = win[2]
    if a is not None: line[:, :max(a - o, 0)] = np.nan; line[:, max(b - o, 0):] = np.nan
    m = np.isfinite(line[0])
    if m.sum() < 30: print('empty', spec); continue
    pp = line[:, m]; c = pp.mean(1); uu, sv, vt = np.linalg.svd((pp - c[:, None]).T, full_matrices=False); u = vt[0]
    if u @ (pp[:, -1] - pp[:, 0]) < 0: u = -u
    d2 = np.nanmean((nbr - line)[:, m], axis=1); nrm = np.cross(u, d2); nrm /= np.linalg.norm(nrm); nrm *= sgn * (1 if kind == 'col' else -1); v = -nrm
    t = (pp - c[:, None]).T @ u; wv = (pp - c[:, None]).T @ v; ext = 300; hv = int(min(max(260, np.abs(wv).max() + 160), 700)); O = c + (t.min() - ext) * u - hv * v; nu = int(t.max() - t.min() + 2 * ext); nv = 2 * hv
    im = plane_section(O, u, v, nu, nv); rgb = cv2.cvtColor(np.clip(im * 1.15, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    n = np.cross(u, v); n /= np.linalg.norm(n); ys, xs = np.nonzero(S); q = P[:, ys, xs] - O[:, None]; mm = np.abs(n @ q) < 1.0
    aa = (v @ q[:, mm]).astype(int); bb = (u @ q[:, mm]).astype(int); cc = stat[ys[mm], xs[mm]]; ok = (aa >= 1) & (aa < nv - 1) & (bb >= 0) & (bb < nu)
    col = np.array([(0, 0, 0), (0, 255, 255), (0, 230, 0), (0, 140, 255)], np.uint8)
    for da in (0, 1): rgb[aa[ok] + da, bb[ok]] = col[cc[ok]]
    cv2.putText(rgb, '%s %s  %s = %d (repere X5b) ; cote air en haut ; 1 px = 1 voxel' % (tag, 'colonne x' if kind == 'col' else 'rangee y', '', pos), (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    ims.append(rgb); print(spec, rgb.shape, flush=True)
Wm = max(i.shape[1] for i in ims); canv = [np.pad(i, ((0, 6), (0, Wm - i.shape[1]), (0, 0)), constant_values=255) for i in ims]
cv2.imwrite(out, np.vstack(canv), [cv2.IMWRITE_JPEG_QUALITY, 88]); print('written', out)
