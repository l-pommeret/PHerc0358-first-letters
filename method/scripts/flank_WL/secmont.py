"""secmont.py FRAME.npz OUT.png a0,a1,b0,b1 off0,off1,... [zoom] [ncol] : montage of CT sections (plane tr,n) with W2 overlaid."""
import sys, os, numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vol import Vol
K = '/workdir/pommeret/ink0306/prix_out/fable0358_gauche/keep/'
f = np.load(sys.argv[1]); o, tr, tc, n = f['o'], f['tr'], f['tc'], f['n']; out = sys.argv[2]; A0, A1, B0, B1 = map(float, sys.argv[3].split(',')); offs = list(map(float, sys.argv[4].split(',')))
z = float(sys.argv[5]) if len(sys.argv) > 5 else 1; ncol = int(sys.argv[6]) if len(sys.argv) > 6 else 3
V = Vol(K + 'volU.npy'); g = np.load(K + 'Wv2_geom.npz'); Q = g['Q']; valid = g['valid']; sup = g['support']; ys, xs = np.nonzero(valid); P = Q[:, ys, xs].T.astype(np.float64); Sm = sup[ys, xs]
aa, bb = np.meshgrid(np.arange(A0, A1, 1 / z), np.arange(B1, B0, -1 / z), indexing='xy'); tiles = []
for off in offs:
    oo = o + off * tc; im = V.sample(oo[None, None] + aa[..., None] * tr[None, None] + bb[..., None] * n[None, None], order=1)
    rgb = cv2.cvtColor(np.clip((im - 40) * 1.6, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    dd = (P - oo) @ tc; m = np.abs(dd) < 0.6; a = (((P[m] - oo) @ tr - A0) * z).round().astype(int); b = ((B1 - (P[m] - oo) @ n) * z).round().astype(int); s = Sm[m]
    ok = (a >= 0) & (a < rgb.shape[1]) & (b >= 0) & (b < rgb.shape[0]); rgb[b[ok & s], a[ok & s]] = (0, 255, 255); rgb[b[ok & ~s], a[ok & ~s]] = (0, 140, 255)
    for t in np.arange(np.ceil(A0 / 100) * 100, A1, 100):
        x = int((t - A0) * z); cv2.line(rgb, (x, rgb.shape[0] - 10), (x, rgb.shape[0]), (255, 255, 255), 1); cv2.putText(rgb, '%d' % t, (x + 2, rgb.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 0), 1)
    for t in np.arange(np.ceil(B0 / 100) * 100, B1, 100):
        y = int((B1 - t) * z); cv2.line(rgb, (0, y), (10, y), (255, 255, 255), 1); cv2.putText(rgb, '%d' % t, (12, y + 4), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 0), 1)
    cv2.putText(rgb, 'off %d' % off, (40, 22), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 0), 2); cv2.rectangle(rgb, (0, 0), (rgb.shape[1] - 1, rgb.shape[0] - 1), (0, 0, 255), 1); tiles.append(rgb)
while len(tiles) % ncol: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + ncol]) for i in range(0, len(tiles), ncol)]))
