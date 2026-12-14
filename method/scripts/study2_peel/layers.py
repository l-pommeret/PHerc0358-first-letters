"""layers.py STACK.npy OUT.npz : all air->papyrus top faces in a thick stack (index increasing into papyrus), labelled into
connected surface patches. Saves sparse crossing voxels (k,y,x,sub,label) and a table of components."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
os.environ.setdefault('OMP_NUM_THREADS', '4')
from scipy import ndimage as ndi
st = np.load(sys.argv[1], mmap_mode='r'); out = sys.argv[2]
T, Tair, nair = 100.0, 92.0, 2
D, H, W = st.shape
valid = np.asarray(st[D // 2]) > 0
C = np.zeros((D, H, W), bool); SUB = np.zeros((D, H, W), np.uint8)   # sub-plane fraction *200
prev = [None] * (nair + 2)
G = [None] * D
def g(k):
    return ndi.gaussian_filter(np.asarray(st[k]).astype(np.float32), 1.5)
buf = {}
for k in range(D):
    buf[k] = g(k)
    if k >= nair + 1:
        a = buf[k - 1]; b = buf[k]
        c = (a < T) & (b >= T) & valid
        for j in range(1, nair + 1): c &= buf[k - j] < Tair   # planes k-1..k-nair are air (k-1 already < T)
        C[k] = c
        frac = np.clip((T - a) / np.maximum(b - a, 1e-3), 0, 1)
        SUB[k] = (frac * 200).astype(np.uint8)
    if k - nair - 1 in buf: del buf[k - nair - 1]
    if k % 16 == 0: print('plane', k, int(C[k].sum()), flush=True)
print('crossings', int(C.sum()), flush=True)
Cd = ndi.binary_dilation(C, structure=np.ones((3, 1, 1), bool))
lab, n = ndi.label(Cd, structure=np.ones((3, 3, 3), bool)); del Cd
print('components', n, flush=True)
kk, yy, xx = np.nonzero(C); L = lab[kk, yy, xx]; del lab
sub = (kk - 1) + SUB[kk, yy, xx].astype(np.float32) / 200.0
cnt = np.bincount(L, minlength=n + 1)
order = np.argsort(-cnt); keep = order[cnt[order] >= 3000]
remap = np.zeros(n + 1, np.int32); remap[keep] = np.arange(1, len(keep) + 1)
L2 = remap[L]; m = L2 > 0
print('kept components', len(keep), 'covering', float(m.mean()), 'of crossings; top sizes', cnt[keep][:20].tolist(), flush=True)
np.savez_compressed(out, k=kk[m].astype(np.uint8), y=yy[m].astype(np.uint16), x=xx[m].astype(np.uint16), sub=sub[m].astype(np.float16), lab=L2[m].astype(np.int32),
                    sizes=cnt[keep], shape=np.array([D, H, W]))
