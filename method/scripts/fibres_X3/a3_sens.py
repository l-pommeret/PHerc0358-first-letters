"""a3_sens.py FF.npz [FF2.npz ...] : displacement (new - X1 chart, px) of the flattening at the centres, tops and bottoms of the X1 signs (boxes of the X1 ink map, a posteriori)."""
import sys, numpy as np
from scipy.interpolate import LinearNDInterpolator
F = '/workdir/pommeret/ink0306/prix_out/fable0358_flanc/'; mk = np.load(F + 'keep/X1_masks.npz'); MM = 9.362e-3
box = {}
for n in range(1, 14):
    ys, xs = np.nonzero(mk['hard%d' % n]); box[n] = (ys.min(), ys.max(), xs.min(), xs.max())
for p in sys.argv[1:]:
    f = np.load(p); k = f['keep']; st = int(f['step']); x = f['nx'][k] * st; y = f['ny'][k] * st; sel = (y > 900) & (y < 3400) & (x < 4400)
    iu = LinearNDInterpolator(np.stack([x[sel], y[sel]], 1), np.stack([f['u'][k][sel] - x[sel], f['v'][k][sel] - y[sel]], 1))
    def newbox(n):
        y0, y1, x0, x1 = box[n]; ys, xs = np.nonzero(mk['hard%d' % n][y0:y1 + 1, x0:x1 + 1]); ys = ys[::7] + y0; xs = xs[::7] + x0; d = iu(np.stack([xs, ys], 1)); ok = np.isfinite(d[:, 0]); Y = ys[ok] + d[ok, 1]; X = xs[ok] + d[ok, 0]
        return Y.min(), Y.max(), X.min(), X.max()
    nb = {n: newbox(n) for n in (1, 6, 7, 8, 9, 10, 11, 12, 13)}
    r3t = np.median([nb[n][0] for n in (7, 8, 9)]); r3b = np.median([nb[n][1] for n in (7, 8, 9)]); r4t = np.median([nb[n][0] for n in (11, 12)]); r4b = np.median([nb[n][1] for n in (11, 12)])
    print('%-22s sign 6: dy %+4.0f dx %+4.0f px, top %+.2f bottom %+.2f mm vs row 3 | sign 10: dy %+4.0f dx %+4.0f px, top %+.2f bottom %+.2f mm vs row 4 | sign 13: dy %+4.0f dx %+4.0f | sign 1: dy %+4.0f' % (
        p.split('/')[-1], nb[6][0] - box[6][0], nb[6][2] - box[6][2], (nb[6][0] - r3t) * MM, (nb[6][1] - r3b) * MM, nb[10][0] - box[10][0], nb[10][2] - box[10][2], (nb[10][0] - r4t) * MM, (nb[10][1] - r4b) * MM,
        nb[13][0] - box[13][0], nb[13][2] - box[13][2], nb[1][0] - box[1][0]), flush=True)
