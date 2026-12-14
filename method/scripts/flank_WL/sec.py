"""sec.py Y,X OUT_PREFIX [A0,A1,B0,B1] [offs] : CT sections in the plane (tr, n) of the W2 chart at chart point (Y,X), shifted by offsets along tc.
W2 surface overlaid (yellow = measured interface, orange = interpolated). Left of image = left of rows. +n (air side) up."""
import sys, os, numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vol import Vol
K = '/workdir/pommeret/ink0306/prix_out/fable0358_gauche/keep/'
g = np.load(K + 'Wv2_geom.npz'); Q = g['Q']; valid = g['valid']; sup = g['support']
V = Vol(K + 'volU.npy')
y0, x0 = map(int, sys.argv[1].split(',')); out = sys.argv[2]
A0, A1, B0, B1 = map(int, sys.argv[3].split(',')) if len(sys.argv) > 3 else (-1500, 500, -400, 400)
offs = list(map(int, sys.argv[4].split(','))) if len(sys.argv) > 4 else [-300, -150, 0, 150, 300]
d = 80
tr = Q[:, y0, x0 + d] - Q[:, y0, x0 - d]; tr /= np.linalg.norm(tr); tc = Q[:, y0 + d, x0] - Q[:, y0 - d, x0]; tc -= (tc @ tr) * tr; tc /= np.linalg.norm(tc)
n = np.cross(tr, tc); n /= np.linalg.norm(n)
Nn = g['N'][:, y0, x0].astype(np.float32)
if n @ Nn < 0: n = -n
o = Q[:, y0, x0].astype(np.float64)
print('o zyx', o.round(1), 'tr', tr.round(3), 'tc', tc.round(3), 'n', n.round(3), 'N.n', float(n @ Nn))
np.savez(out + '_frame.npz', o=o, tr=tr, tc=tc, n=n)
aa, bb = np.meshgrid(np.arange(A0, A1 + 1), np.arange(B1, B0 - 1, -1), indexing='xy')
ys, xs = np.nonzero(valid); P = Q[:, ys, xs].T.astype(np.float64); Sm = sup[ys, xs]
for off in offs:
    oo = o + off * tc
    pts = oo[None, None] + aa[..., None] * tr[None, None] + bb[..., None] * n[None, None]
    im = V.sample(pts); im8 = np.clip((im - 40) * 1.6, 0, 255).astype(np.uint8); rgb = cv2.cvtColor(im8, cv2.COLOR_GRAY2BGR)
    dd = (P - oo) @ tc; m = np.abs(dd) < 0.7
    a = ((P[m] - oo) @ tr - A0).round().astype(int); b = (B1 - (P[m] - oo) @ n).round().astype(int); s = Sm[m]
    ok = (a >= 0) & (a <= A1 - A0) & (b >= 0) & (b <= B1 - B0)
    ov = rgb.copy(); ov[b[ok & s], a[ok & s]] = (0, 255, 255); ov[b[ok & ~s], a[ok & ~s]] = (0, 140, 255)
    cv2.putText(ov, 'off %d along columns ; a %d..%d (0 = anchor), +n up' % (off, A0, A1), (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
    for t in range(A0 - A0 % 100 + 100, A1, 100): cv2.line(ov, (t - A0, B1 - B0 - 12), (t - A0, B1 - B0), (255, 255, 255) if t % 500 else (0, 0, 255), 1)
    cv2.imwrite('%s_%+04d.png' % (out, off), np.vstack([ov, rgb]))
    np.save('%s_%+04d_raw.npy' % (out, off), im.astype(np.uint8))
