"""xsec.py : oblique cross-sections of the CT through F1 near the left edge of row 2, with the F1 surface overlaid."""
import sys, os, json, numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vol import Vol
K = '/workdir/pommeret/ink0306/prix_out/fable0358_2/'
g = np.load(K + 'keep/F1_geom.npz'); Q = g['Q']; valid = g['valid']; sup = g['support']
V = Vol('keep/volA.npy')
def frame(y, x, d=60):
    tr = Q[:, y, x + d] - Q[:, y, x - d]; tr /= np.linalg.norm(tr); tc = Q[:, y + d, x] - Q[:, y - d, x]; tc /= np.linalg.norm(tc)
    n = np.cross(tr, tc); n /= np.linalg.norm(n); return tr, tc, n
y0, x0 = 1680, 800
tr, tc, n = frame(y0, x0); o = Q[:, y0, x0].astype(np.float64)
print('origin zyx', o, 'tr', tr, 'tc', tc, 'n', n)
A, B = 700, 420
aa, bb = np.meshgrid(np.arange(-A, A + 1), np.arange(-B, B + 1), indexing='xy')
ys, xs = np.nonzero(valid); P = Q[:, ys, xs].T.astype(np.float64); Sm = sup[ys, xs]
tiles = []
for off in [-500, -300, -150, 0, 150, 300, 500, 700]:
    oo = o + off * tc
    pts = oo[None, None] + aa[..., None] * tr[None, None] + bb[..., None] * n[None, None]
    im = V.sample(pts); im = np.clip((im - 40) * 1.6, 0, 255).astype(np.uint8); rgb = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    d = (P - oo) @ tc; m = np.abs(d) < 0.7
    a = ((P[m] - oo) @ tr + A).round().astype(int); b = ((P[m] - oo) @ n + B).round().astype(int); s = Sm[m]
    ok = (a >= 0) & (a <= 2 * A) & (b >= 0) & (b <= 2 * B)
    rgb[b[ok & s], a[ok & s]] = (0, 255, 255); rgb[b[ok & ~s], a[ok & ~s]] = (0, 140, 255)
    cv2.putText(rgb, 'off %d (along columns), left = left of rows' % off, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
    cv2.imwrite('view/xsec_row_%+04d.png' % off, rgb)
np.savez('keep/frame0.npz', o=o, tr=tr, tc=tc, n=n)
