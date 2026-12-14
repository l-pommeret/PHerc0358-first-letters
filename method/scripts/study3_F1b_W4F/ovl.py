"""ovl.py STACK.npy MAP.npy y0,y1,x0,x1 OUT.png plane:lo:hi [scale] : CT plane with the 0.5 contour of a reader map (inspection only)."""
import sys, numpy as np, cv2
sys.dont_write_bytecode = True
st = np.load(sys.argv[1], mmap_mode='r'); mp = np.load(sys.argv[2], mmap_mode='r'); y0, y1, x0, x1 = map(int, sys.argv[3].split(',')); out = sys.argv[4]
k, lo, hi = sys.argv[5].split(':'); sc = float(sys.argv[6]) if len(sys.argv) > 6 else 2
a = np.asarray(st[int(k), y0:y1, x0:x1]).astype(np.float32); t = (255 * np.clip((a - float(lo)) / (float(hi) - float(lo)), 0, 1)).astype(np.uint8)
t = cv2.resize(t, None, fx=sc, fy=sc, interpolation=cv2.INTER_LANCZOS4); rgb = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
m = np.nan_to_num(np.asarray(mp[y0:y1, x0:x1]).astype(np.float32)); m = cv2.resize(m, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
for thr, col in ((0.5, (0, 220, 255)), (0.35, (255, 140, 0))):
    cs, _ = cv2.findContours((m > thr).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rgb, cs, -1, col, 1)
cv2.imwrite(out, rgb); print(rgb.shape)
