"""sec2.py OUT.jpg TAG kind:pos:a:b ... : plane CT sections along a chart column (col:X) or row (row:Y) of a window, air side up, with on the CT:
 yellow = X5b ; this study: green = locked on a measured air face, cyan = locked on a joint, magenta = carried by the layering (no face measured) ;
 orange (thin) = the surface followed by fable0358_deroule (exploration with free joints) at the same place.  Nothing else is drawn."""
from lib import *
import cv2
out, tag = sys.argv[1], sys.argv[2]; s = np.load(f'{T0}/keep/{tag}_state.npz'); P = s['P']; S = s['S']; it = s['it']; cls = s['cls']; win = s['win']; H, W = S.shape; sgn = float(s['sgn'])
e = np.load(f'/workdir/pommeret/ink0306/prix_out/fable0358_deroule/surfaces/states/{tag[0]}x_explo.npz'); Pe = e['P']; Se = e['S'] & (e['it'] > 0)
stat = np.zeros((H, W), np.uint8); stat[S & (it == 0)] = 1; stat[cls == 2] = 2; stat[cls == 3] = 3; stat[cls == 4] = 4; ims = []
for spec in sys.argv[3:]:
    f = spec.split(':'); kind = f[0]; pos = int(f[1]); a = int(f[2]); b = int(f[3])
    if kind == 'col': j = pos - win[2]; line = P[:, :, j].copy(); nbr = P[:, :, min(j + 8, W - 1)]; o = win[0]
    else: i = pos - win[0]; line = P[:, i, :].copy(); nbr = P[:, min(i + 8, H - 1), :]; o = win[2]
    line[:, :max(a - o, 0)] = np.nan; line[:, max(b - o, 0):] = np.nan; m = np.isfinite(line[0])
    if m.sum() < 30: print('empty', spec); continue
    pp = line[:, m]; c = pp.mean(1); uu, sv, vt = np.linalg.svd((pp - c[:, None]).T, full_matrices=False); u = vt[0]
    if u @ (pp[:, -1] - pp[:, 0]) < 0: u = -u
    d2 = np.nanmean((nbr - line)[:, m], axis=1); nrm = np.cross(u, d2); nrm /= np.linalg.norm(nrm); nrm *= sgn * (1 if kind == 'col' else -1); v = -nrm
    t = (pp - c[:, None]).T @ u; wv = (pp - c[:, None]).T @ v; ext = 150; hv = int(min(max(220, np.abs(wv).max() + 140), 600)); O = c + (t.min() - ext) * u - hv * v; nu = int(t.max() - t.min() + 2 * ext); nv = 2 * hv
    im = plane_section(O, u, v, nu, nv); rgb = cv2.cvtColor(np.clip(im * 1.15, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); n = np.cross(u, v); n /= np.linalg.norm(n)
    def draw(Pq, mask, colors, lab, thick):
        ys, xs = np.nonzero(mask); q = Pq[:, ys, xs] - O[:, None]; mm = np.abs(n @ q) < 1.0
        aa = (v @ q[:, mm]).astype(int); bb = (u @ q[:, mm]).astype(int); cc = lab[ys[mm], xs[mm]]; ok = (aa >= 1) & (aa < nv - 2) & (bb >= 0) & (bb < nu)
        for da in range(thick): rgb[aa[ok] + da, bb[ok]] = colors[cc[ok]]
    draw(Pe, Se, np.array([(0, 140, 255)] * 5, np.uint8), stat, 1)
    draw(P, S, np.array([(0, 0, 0), (0, 255, 255), (0, 230, 0), (255, 255, 0), (255, 0, 255)], np.uint8), stat, 2)
    cv2.putText(rgb, '%s %s = %d, %d..%d (repere X5b) ; air en haut ; 1 px = 1 voxel' % (tag, 'colonne x' if kind == 'col' else 'rangee y', pos, a, b), (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    ims.append(rgb); print(spec, rgb.shape, flush=True)
Wm = max(i.shape[1] for i in ims); canv = [np.pad(i, ((0, 6), (0, Wm - i.shape[1]), (0, 0)), constant_values=255) for i in ims]
cv2.imwrite(out, np.vstack(canv), [cv2.IMWRITE_JPEG_QUALITY, 90]); print('written', out)
