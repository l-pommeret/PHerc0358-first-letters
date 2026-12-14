"""v_ct.py STACK.npy planes(a-b) y0,y1,x0,x1 OUT.png [scale] [labels.npz] : mean of CT planes of a flattened stack over a window (grey), optional outline of the patches (src)."""
import sys, numpy as np, cv2
sys.dont_write_bytecode = True
st = np.load(sys.argv[1], mmap_mode='r'); a, b = map(int, sys.argv[2].split('-')); y0, y1, x0, x1 = map(int, sys.argv[3].split(',')); out = sys.argv[4]; sc = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
im = np.asarray(st[a:b + 1, y0:y1, x0:x1]).astype(np.float32).mean(0); v = im > 0
lo, hi = np.percentile(im[v], [1, 99.5]); g = np.clip((im - lo) / (hi - lo), 0, 1); rgb = np.stack([g, g, g], -1); rgb[~v] = (0.8, 0.85, 0.95)
if len(sys.argv) > 6:
    src = np.load(sys.argv[6])['src'][y0:y1, x0:x1]
    for s, col in ((2, (0.2, 1, 0.2)), (3, (1, 0.3, 0.3))):
        m = (src == s).astype(np.uint8); e = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0; rgb[e] = col
rgb = cv2.resize(rgb, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
cv2.imwrite(out, (rgb[..., ::-1] * 255).astype(np.uint8)); print(out, rgb.shape)
