#!/usr/bin/env python3
"""cover_test.py STACK.npy GEOM.npz OUT_PREFIX : synthetic covering control. On a 25-plane stack (plane 12 = interface), the planes
above the face (d <= -g) of the whole map are replaced by the same planes taken from a laterally shifted copy of the stack
(shift chosen so that open letters receive the thin-gap/contact cover of another zone). Writes OUT_g<g>_stack.npy for g in 2,3,4,6."""
import sys, numpy as np
st = np.load(sys.argv[1]); out = sys.argv[3]; D, H, W = st.shape
dy, dx = int(sys.argv[4]), int(sys.argv[5])
don = np.roll(st, (dy, dx), (1, 2))
valid = st[12] > 0
for g in [2, 3, 4, 6]:
    o = st.copy(); k = 12 - g + 1          # planes 0..k-1 have d <= -g
    m = (don[12] > 0) & valid
    o[:k][:, m] = don[:k][:, m]
    np.save(f'{out}_g{g}_stack.npy', o)
print('COVER_DONE')
