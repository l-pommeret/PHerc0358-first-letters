"""ridge.py STACK.npy Se.npy MAP.npy OUT_PREFIX [centre=12] : thin bright off-axis ridges just above the interface (curled crackle rims),
counted (not energy-weighted) so that the tall rims of scales do not dominate. CT only; reader map used only for the correlation printed."""
import sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts')
from flib import *
st = np.load(sys.argv[1], mmap_mode='r'); Se = np.load(sys.argv[2]); rv = np.nan_to_num(np.load(sys.argv[3]).astype(np.float32)); out = sys.argv[4]; C = int(sys.argv[5]) if len(sys.argv) > 5 else 12
def hess(a, s):
    g = gb(a, s); xx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3); yy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3); xy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
    tr = xx + yy; df = np.sqrt((xx - yy) ** 2 + 4 * xy * xy); l1 = (tr - df) / 2; l2 = (tr + df) / 2   # l1 <= l2
    th = 0.5 * np.arctan2(2 * xy, xx - yy)     # orientation of the principal curvature axis
    return l1, l2, th
res = {}
for dk in (-2, -1, 0, 1):
    a = np.asarray(st[C + dk]).astype(np.float32)
    for pol, b in (('bright', a), ('dark', 255 - a)):
        l1, l2, th = hess(b, 1.0)
        r = np.maximum(-l1, 0) - np.maximum(np.abs(l2), 0) * 0.5      # line-like bright ridge strength
        offw = np.sin(2 * th) ** 2                                   # 0 if the ridge is horizontal/vertical, 1 at 45 deg
        for q in (90, 95):
            t = np.percentile(r[Se][::11], q); m = (r > t)
            d_all = m.astype(np.float32); d_off = (m & (offw > 0.5)).astype(np.float32)
            line = f'plane {dk:+d} {pol} q{q}'
            for s in (8, 14):
                line += f' | s{s} all {corr(gb(d_all, s), rv, Se):.3f} off {corr(gb(d_off, s), rv, Se):.3f} ax {corr(gb(d_all - d_off, s), rv, Se):.3f}'
            print(line, flush=True); res[(dk, pol, q)] = d_off
np.savez_compressed(out + '_ridge.npz', **{f'p{dk:+d}_{pol}_q{q}': v.astype(np.uint8) for (dk, pol, q), v in res.items()})
