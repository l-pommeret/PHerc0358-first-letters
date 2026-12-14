#!/usr/bin/env python3
"""crop.py OUT.png r0,r1,c0,c1 lo,hi scale MAP1 [MAP2 ...] : side-by-side crops of maps (npz 'array' or npy), tone lo..hi -> white..black"""
import sys, numpy as np, cv2
R = '/workdir/pommeret/ink0306/prix_out/fable0358_contact/'
r0, r1, c0, c1 = map(int, sys.argv[2].split(',')); lo, hi = map(float, sys.argv[3].split(',')); sc = float(sys.argv[4])
ims = []
for t in sys.argv[5:]:
    if t.startswith('ct:'):            # ct:STACK.npy:plane
        _, f, k = t.split(':'); a = np.load(f if f.startswith('/') else R + f, mmap_mode='r')[int(k), r0:r1, c0:c1]; im = np.asarray(a).astype(np.uint8)
    else:
        p = t if t.startswith('/') else R + 'maps/' + t + ('' if t.endswith('.npz') else '.npz')
        a = np.load(p)['array'][r0:r1, c0:c1].astype(np.float32); im = (255 * (1 - np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0, 1))).astype(np.uint8)
    im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
    ims.append(im); ims.append(np.full((im.shape[0], 6), 128, np.uint8))
cv2.imwrite(sys.argv[1], np.hstack(ims[:-1]))
