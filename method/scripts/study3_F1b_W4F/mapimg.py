"""mapimg.py MAP.npy MASK.npy y0,y1,x0,x1 OUT.png lo hi [sigma] [scale] : grey image of a map (dark = high), outside mask light grey."""
import sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts')
from flib import *
m = np.nan_to_num(np.load(sys.argv[1]).astype(np.float32)); M = np.load(sys.argv[2]); y0, y1, x0, x1 = map(int, sys.argv[3].split(',')); out = sys.argv[4]
lo, hi = float(sys.argv[5]), float(sys.argv[6]); s = float(sys.argv[7]) if len(sys.argv) > 7 else 0; sc = float(sys.argv[8]) if len(sys.argv) > 8 else .5
if s > 0: m = nconv(m, M, s)
t = 255 - n8(m, lo, hi); t[~M] = 215
cv2.imwrite(out, cv2.resize(t[y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)); print(np.percentile(m[M][::9], [50, 90, 99, 99.9]))
