"""quick.py NAME OUT.png [scale] [y0,y1,x0,x1]: quick panel rv3 reverse | forward | CT plane 12 | support/src for stack keep/NAME_stack.npy."""
import sys, os, numpy as np, cv2
sys.dont_write_bytecode = True
n = sys.argv[1]; out = sys.argv[2]; sc = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
st = np.load('keep/%s_stack.npy' % n, mmap_mode='r'); g = np.load('keep/%s_geom.npz' % n); H, W = st.shape[1:]
y0, y1, x0, x1 = map(int, sys.argv[4].split(',')) if len(sys.argv) > 4 else (0, H, 0, W)
def M(t):
    p = 'maps/%s_%s.npz' % (n, t)
    if not os.path.exists(p): return np.full((y1 - y0, x1 - x0), 128, np.uint8)
    a = np.load(p)['array'].astype(np.float32)[y0:y1, x0:x1]; return np.where(np.isfinite(a), 255 - np.clip((a - 0.28) / (0.78 - 0.28), 0, 1) * 255, 128).astype(np.uint8)
ct = np.clip((np.asarray(st[12, y0:y1, x0:x1]).astype(np.float32) - 60) * 2.0, 0, 255).astype(np.uint8)
s8 = (g['support'][y0:y1, x0:x1] * 255).astype(np.uint8); s8[~g['valid'][y0:y1, x0:x1]] = 90
cp = 'keep/%s_chart.npz' % n
if os.path.exists(cp):
    c = np.load(cp)
    if 'src' in c.files: s8 = np.where(c['src'][y0:y1, x0:x1] == 2, (s8 // 2 + 60), s8).astype(np.uint8); s8[~g['valid'][y0:y1, x0:x1]] = 0
def lab(im, t):
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    for x in range(x0 - x0 % 100 + 100, x1, 100): cv2.line(im, (x - x0, 0), (x - x0, 12), (0, 0, 255), 1); cv2.putText(im, str(x), (x - x0 + 2, 24), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 255), 1)
    for y in range(y0 - y0 % 100 + 100, y1, 100): cv2.line(im, (0, y - y0), (12, y - y0), (0, 0, 255), 1); cv2.putText(im, str(y), (14, y - y0 + 4), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 255), 1)
    cv2.putText(im, t, (200, 50), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 160, 0), 2); return im
tiles = [lab(M('rv3_o+00_reverse'), 'rv3 reverse'), lab(M('rv3_o+00_forward'), 'rv3 forward'), lab(ct, 'CT plane 12'), lab(s8, 'support (dim = limb)')]
big = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]); cv2.imwrite(out, cv2.resize(big, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)); print(big.shape)
