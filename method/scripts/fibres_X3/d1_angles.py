"""d1_angles.py STACK.npy SRC.npz INK.npz TAG [Y0,Y1,X0,X1] : local direction of the two fibre families on a flattened stack, per patch (W5 / flank), per depth plane.
Structure tensor in blocks of 320 px (step 80), lines within +-30 deg of the family centre (re-centred), ink pixels (> 0.42, dilated 6 px) excluded."""
import sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/people/pommeret/vesuvius/agents/fable0358_flanc2/scripts')
from fiblib import *
st = np.load(sys.argv[1], mmap_mode='r'); src = np.load(sys.argv[2])['src']; ink = np.load(sys.argv[3])['array'].astype(np.float32); TAG = sys.argv[4]
H, W = st.shape[1:]; src = src[:H, :W]; ink = ink[:H, :W]; noink = ~(ndi.binary_dilation(np.nan_to_num(ink) > 0.42, iterations=6))
Y0, Y1, X0, X1 = map(int, sys.argv[5].split(',')) if len(sys.argv) > 5 else (900, 3300, 300, 4300)
res = {}
for name, pl in [('p13-14', (13, 14)), ('p15-16', (15, 16)), ('p17-19', (17, 19))]:
    img = np.asarray(st[pl[0]:pl[1] + 1, Y0:Y1, X0:X1]).astype(np.float32).mean(0); valid = (np.asarray(st[12, Y0:Y1, X0:X1]) > 0)
    gx, gy, m = grad(img, valid, 2.0); m &= noink[Y0:Y1, X0:X1]
    for fam, cen in (('H', 0.0), ('V', 90.0)):
        A, C, Fr, ys, xs = angle_map(gx, gy, m, cen, 30.0, 320, 80); res[name + fam] = (A, C, Fr)
        s = src[Y0:Y1, X0:X1][np.ix_(ys, xs)]; near = (xs + X0)[None, :] < (2700 + (X0 - 300 if False else 0))
        for lab, sel in (('W5 all', s == 1), ('flank all', s == 2)):
            a = A[sel & np.isfinite(A)] - cen
            if a.size: print('%s %s %-11s n=%4d angle-centre median %+6.2f  IQR %+6.2f..%+6.2f  pct 5/95 %+6.2f %+6.2f  rms %.2f' % (name, fam, lab, a.size, np.median(a), *np.percentile(a, [25, 75]), *np.percentile(a, [5, 95]), np.sqrt((a ** 2).mean())))
np.savez_compressed('keep/d1_angles_%s.npz' % TAG, ys=ys + Y0, xs=xs + X0, **{k + '_A': v[0] for k, v in res.items()}, **{k + '_C': v[1] for k, v in res.items()})
