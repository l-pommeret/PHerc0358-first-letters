import sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts')
from flib import *
tag = sys.argv[1]; y0, y1, x0, x1 = map(int, sys.argv[2].split(','))
z = np.load(f'{tag}_ridge.npz'); Se = np.load(f'{tag}_Se.npy'); rv = np.nan_to_num(np.load(f'{tag}_rv3cons.npy').astype(np.float32))
c = sum(z[k].astype(np.float32) for k in z.files if 'q90' in k and ('p-1' in k or 'p+0' in k or 'p+1' in k)) / 6; np.save(f'{tag}_rdg.npy', c.astype(np.float16))
Sd = dilate(Se, 12)
for s in (6, 10, 16):
    f = nconv(c, Sd, s); lo, hi = np.percentile(f[Se][::7], [40, 99.5]); print('s', s, 'corr', corr(f, rv, Se), 'lo hi', lo, hi)
    t = 255 - n8(f, lo, hi); t[~Sd] = 215
    cv2.imwrite(f'{tag}_rdg_s{s}.png', cv2.resize(t[y0:y1, x0:x1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
