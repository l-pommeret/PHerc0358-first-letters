import sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts')
from flib import *
tag = sys.argv[1]; y0, y1, x0, x1 = map(int, sys.argv[2].split(','))
z = np.load(f'{tag}_off.npz'); Se = np.load(f'{tag}_Se.npy'); rv = np.nan_to_num(np.load(f'{tag}_rv3cons.npy').astype(np.float32))
c = sum(z[f'p{d:+d}'].astype(np.float32) for d in (-1, 0, 1)) / 3; np.save(f'{tag}_crk3.npy', c)
for s in (4, 8, 14):
    f = gb(c, s); lo, hi = np.percentile(f[Se][::7], [50, 99.3]); print('s', s, 'corr', corr(f, rv, Se), 'lo hi', lo, hi)
    t = 255 - n8(f, lo, hi); t[~dilate(Se, 12)] = 215
    cv2.imwrite(f'{tag}_crk_s{s}.png', cv2.resize(t[y0:y1, x0:x1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
t = 255 - n8(rv, .2, .7); cv2.imwrite(f'{tag}_rv_win.png', cv2.resize(t[y0:y1, x0:x1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
