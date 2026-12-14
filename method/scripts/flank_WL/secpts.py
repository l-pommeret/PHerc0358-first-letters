"""secpts.py FRAME.npz OUT.png c a0,a1,b0,b1 zoom PTS.npz[:key] ... : section with 3D point sets (zyx, (N,3)) overlaid in colours."""
import sys, os, numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace2d import sample
f = np.load(sys.argv[1]); o, tr, tc, n = f['o'], f['tr'], f['tc'], f['n']; out = sys.argv[2]; c = float(sys.argv[3]); A0, A1, B0, B1 = map(float, sys.argv[4].split(',')); z = float(sys.argv[5])
aa, bb = np.meshgrid(np.arange(A0, A1, 1 / z), np.arange(B1, B0, -1 / z), indexing='xy'); oo = o + c * tc
im, _ = sample((oo[None, None] + aa[..., None] * tr[None, None] + bb[..., None] * n[None, None]).astype(np.float32), order=1)
rgb = cv2.cvtColor(np.clip((im - 40) * 1.6, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
cols = [(0, 255, 255), (0, 0, 255), (0, 255, 0), (255, 0, 255), (255, 128, 0), (255, 255, 0)]
for k, spec in enumerate(sys.argv[6:]):
    path, key = (spec.split(':') + ['P'])[:2]; P = np.load(path)[key].reshape(-1, 3).astype(np.float64); d = (P - oo) @ tc; m = np.abs(d) < (2.0 if len(P) < 3e6 else 0.6)
    a = (((P[m] - oo) @ tr - A0) * z).round().astype(int); b = ((B1 - (P[m] - oo) @ n) * z).round().astype(int); ok = (a >= 1) & (a < rgb.shape[1] - 1) & (b >= 1) & (b < rgb.shape[0] - 1)
    for dy in (0, 1):
        for dx in (0, 1): rgb[b[ok] + dy, a[ok] + dx] = cols[k % len(cols)]
for t in np.arange(np.ceil(A0 / 100) * 100, A1, 100):
    x = int((t - A0) * z); cv2.line(rgb, (x, rgb.shape[0] - 10), (x, rgb.shape[0]), (255, 255, 255), 1); cv2.putText(rgb, '%d' % t, (x + 2, rgb.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 0), 1)
for t in np.arange(np.ceil(B0 / 100) * 100, B1, 100):
    y = int((B1 - t) * z); cv2.line(rgb, (0, y), (10, y), (255, 255, 255), 1); cv2.putText(rgb, '%d' % t, (12, y + 4), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 0), 1)
cv2.putText(rgb, 'c %d' % c, (40, 22), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 0), 2); cv2.imwrite(out, rgb)
