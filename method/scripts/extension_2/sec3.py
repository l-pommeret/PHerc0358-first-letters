"""sec3.py OUT.jpg A_TAG HOLDOUT.npz|- kind:pos:a:b ... : plane CT sections (air side up) in the frame of a stageA window, drawn from NODE arrays:
 yellow = X5b (truth, from its own chart) ; surface of the follower (HOLDOUT.npz gives hf, cl of a hold-out run ; '-' = the main run):
 white = seed, green = locked on an air face, cyan = locked on a joint, magenta = carried by the layering."""
from lib import *
import cv2
out, tag, ho = sys.argv[1], sys.argv[2], sys.argv[3]; A = np.load(f'{T0}/keep/A_{tag}.npz'); half = int(A['half']); win = A['win']; Pg = A['Pg']; N = A['N']
hf, cl = (A['hfin'], A['cls']) if ho == '-' else (np.load(ho)['hf'], np.load(ho)['cl'])
known = (cl > 0) & np.isfinite(hf); P = Pg - (np.where(known, hf, half)[None] - half) * N; Hn, Wn = known.shape
g = np.load(f'{T0}/keep/XK_meshchart.npz'); P0 = g['P']; V0 = g['valid']; ims = []
for spec in sys.argv[4:]:
    f = spec.split(':'); kind = f[0]; pos = int(f[1]); a = int(f[2]); b = int(f[3])
    if kind == 'col': j = (pos - win[2]) // 2; line = P[:, :, j].copy(); ok = known[:, j].copy(); nbr = P[:, :, min(j + 4, Wn - 1)]; o = win[0]
    else: i = (pos - win[0]) // 2; line = P[:, i, :].copy(); ok = known[i, :].copy(); nbr = P[:, min(i + 4, Hn - 1), :]; o = win[2]
    ok[:max((a - o) // 2, 0)] = False; ok[max((b - o) // 2, 0):] = False
    if ok.sum() < 20: print('empty', spec); continue
    pp = line[:, ok]; c = pp.mean(1); uu, sv, vt = np.linalg.svd((pp - c[:, None]).T, full_matrices=False); u = vt[0]
    if u @ (pp[:, -1] - pp[:, 0]) < 0: u = -u
    nm = N[:, :, j][:, ok].mean(1) if kind == 'col' else N[:, i, :][:, ok].mean(1); v = -(nm - (nm @ u) * u); v /= np.linalg.norm(v)
    t = (pp - c[:, None]).T @ u; wv = (pp - c[:, None]).T @ v; ext = 120; hv = int(min(max(200, np.abs(wv).max() + 130), 600)); O = c + (t.min() - ext) * u - hv * v; nu = int(t.max() - t.min() + 2 * ext); nv = 2 * hv
    im = plane_section(O, u, v, nu, nv); rgb = cv2.cvtColor(np.clip(im * 1.15, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); n = np.cross(u, v); n /= np.linalg.norm(n)
    def draw(pts, lab, colors, thick):
        q = pts - O[:, None]; mm = np.abs(n @ q) < 1.2; aa = (v @ q[:, mm]).astype(int); bb = (u @ q[:, mm]).astype(int); cc = lab[mm]; k = (aa >= 1) & (aa < nv - 2) & (bb >= 0) & (bb < nu)
        for da in range(thick): rgb[aa[k] + da, bb[k]] = colors[cc[k]]
    ys, xs = np.nonzero(V0[::2, ::2]); draw(P0[:, ::2, ::2][:, ys, xs], np.zeros(len(ys), int), np.array([(0, 255, 255)], np.uint8), 1)
    ys, xs = np.nonzero(known); draw(P[:, ys, xs], cl[ys, xs].astype(int), np.array([(0, 0, 0), (255, 255, 255), (0, 230, 0), (255, 255, 0), (255, 0, 255)], np.uint8), 2)
    cv2.putText(rgb, '%s %s = %d, %d..%d ; air en haut ; 1 px = 1 voxel' % (tag, 'colonne x' if kind == 'col' else 'rangee y', pos, a, b), (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    ims.append(rgb); print(spec, rgb.shape, flush=True)
Wm = max(i.shape[1] for i in ims); canv = [np.pad(i, ((0, 6), (0, Wm - i.shape[1]), (0, 0)), constant_values=255) for i in ims]
cv2.imwrite(out, np.vstack(canv), [cv2.IMWRITE_JPEG_QUALITY, 90]); print('written', out)
