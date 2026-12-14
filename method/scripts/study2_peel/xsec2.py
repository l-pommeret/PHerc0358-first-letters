"""xsec2.py STACK.npy OUT.png row|col INDEX a0 a1 [zoomz] : cross-section of the thick stack, depth axis vertical (air on top)."""
import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
st = np.load(sys.argv[1], mmap_mode='r'); out = sys.argv[2]; mode = sys.argv[3]; idx = list(map(int, sys.argv[4].split(','))); a0, a1 = int(sys.argv[5]), int(sys.argv[6]); zz = int(sys.argv[7]) if len(sys.argv) > 7 else 3
C = st.shape[0] // 2; secs = []
for i in idx:
    s = np.asarray(st[:, i, a0:a1] if mode == 'row' else st[:, a0:a1, i])
    s = np.repeat(s, zz, 0).copy()
    s[C * zz, ::8] = 255       # dotted line at mesh plane
    secs.append(s); secs.append(np.full((6, s.shape[1]), 255, np.uint8))
Image.fromarray(np.vstack(secs)).save(out)
