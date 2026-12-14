"""crossings.py STACK.npy OUT.npz : all air->papyrus top-face crossings (no labelling; lean memory)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
os.environ.setdefault('OMP_NUM_THREADS', '4')
from scipy import ndimage as ndi
st = np.load(sys.argv[1], mmap_mode='r'); out = sys.argv[2]
T, Tair, nair = 100.0, 92.0, 2
D, H, W = st.shape; valid = np.asarray(st[D // 2]) > 0
buf = {}; Ys = []; Xs = []; Ss = []
for k in range(D):
    buf[k] = ndi.gaussian_filter(np.asarray(st[k]).astype(np.float32), 1.5)
    if k >= nair + 1:
        a = buf[k - 1]; b = buf[k]; c = (a < T) & (b >= T) & valid
        for j in range(1, nair + 1): c &= buf[k - j] < Tair
        yy, xx = np.nonzero(c); frac = np.clip((T - a[yy, xx]) / np.maximum(b[yy, xx] - a[yy, xx], 1e-3), 0, 1)
        Ys.append(yy.astype(np.uint16)); Xs.append(xx.astype(np.uint16)); Ss.append(((k - 1) + frac).astype(np.float16))
    if k - nair - 1 in buf: del buf[k - nair - 1]
    if k % 16 == 0: print('plane', k, flush=True)
y = np.concatenate(Ys); x = np.concatenate(Xs); s = np.concatenate(Ss); print('crossings', len(y), flush=True)
np.savez(out, y=y, x=x, sub=s, shape=np.array([D, H, W]))
