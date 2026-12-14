"""crk2.py STACK.npy SUPPORT(.npy bool | geom.npz) MAP.npy OUT_PREFIX [centre=12] : off-axis crackle energy per plane (CT only), and its
correlation with a reader map on the eroded exposed support (the reader map is used ONLY for this measurement)."""
import sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts')
from flib import *
st = np.load(sys.argv[1], mmap_mode='r'); out = sys.argv[4]; C = int(sys.argv[5]) if len(sys.argv) > 5 else 12
S = np.load(sys.argv[2])['support'] if sys.argv[2].endswith('.npz') else np.load(sys.argv[2])
rv = np.nan_to_num(np.load(sys.argv[3]).astype(np.float32)); valid = np.asarray(st[C]) > 0
Sc = cv2.morphologyEx(S.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0; Se = erode(Sc, 12); np.save(out + '_Se.npy', Se)
print('eroded support mm2', Se.sum() * 9.362e-3 ** 2, flush=True)
offs = {}
for dk in range(-5, 5):
    a = np.asarray(st[C + dk]).astype(np.float32); off, e = offaxis(a)
    cap = np.percentile(off[Se][::11], 99.7); off = np.minimum(off, cap); e = np.minimum(e, np.percentile(e[Se][::11], 99.7))
    line = f'plane {dk:+d} off mean {off[Se].mean():.2f} all mean {e[Se].mean():.2f}'
    for s in (6, 12):
        line += f' | s{s} corr off {corr(gb(off, s), rv, Se):.3f} all {corr(gb(e, s), rv, Se):.3f} ax {corr(gb(e - off, s), rv, Se):.3f}'
    print(line, flush=True); offs[dk] = off
np.savez_compressed(out + '_off.npz', **{f'p{dk:+d}': offs[dk].astype(np.float16) for dk in offs})
