"""seczoom.py FRAME.npz OUT.png off a0,a1,b0,b1 [zoom] : zoomed CT section in plane (tr,n) at offset off along tc, with W2 overlaid."""
import sys, os, numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vol import Vol
K = '/workdir/pommeret/ink0306/prix_out/fable0358_gauche/keep/'
f = np.load(sys.argv[1]); o, tr, tc, n = f['o'], f['tr'], f['tc'], f['n']; out = sys.argv[2]; off = float(sys.argv[3]); A0, A1, B0, B1 = map(float, sys.argv[4].split(',')); z = float(sys.argv[5]) if len(sys.argv) > 5 else 3
V = Vol(K + 'volU.npy')
aa, bb = np.meshgrid(np.arange(A0, A1, 1 / z), np.arange(B1, B0, -1 / z), indexing='xy'); oo = o + off * tc
im = V.sample(oo[None, None] + aa[..., None] * tr[None, None] + bb[..., None] * n[None, None], order=3)
im8 = np.clip((im - 40) * 1.6, 0, 255).astype(np.uint8); rgb = cv2.cvtColor(im8, cv2.COLOR_GRAY2BGR)
if '--nosurf' not in sys.argv:
    g = np.load(K + 'Wv2_geom.npz'); Q = g['Q']; valid = g['valid']; sup = g['support']; ys, xs = np.nonzero(valid); P = Q[:, ys, xs].T.astype(np.float64); Sm = sup[ys, xs]
    dd = (P - oo) @ tc; m = np.abs(dd) < 0.6; a = (((P[m] - oo) @ tr - A0) * z).round().astype(int); b = ((B1 - (P[m] - oo) @ n) * z).round().astype(int); s = Sm[m]
    ok = (a >= 0) & (a < rgb.shape[1]) & (b >= 0) & (b < rgb.shape[0]); rgb[b[ok & s], a[ok & s]] = (0, 255, 255); rgb[b[ok & ~s], a[ok & ~s]] = (0, 140, 255)
for t in np.arange(np.ceil(A0 / 50) * 50, A1, 50):
    x = int((t - A0) * z); cv2.line(rgb, (x, rgb.shape[0] - (14 if t % 100 == 0 else 7)), (x, rgb.shape[0]), (255, 255, 255), 1)
    if t % 100 == 0: cv2.putText(rgb, '%d' % t, (x + 2, rgb.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 0), 1)
for t in np.arange(np.ceil(B0 / 50) * 50, B1, 50):
    y = int((B1 - t) * z); cv2.line(rgb, (0, y), (10, y), (255, 255, 255), 1); cv2.putText(rgb, '%d' % t, (12, y + 4), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 0), 1)
cv2.imwrite(out, rgb)
