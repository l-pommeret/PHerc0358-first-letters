"""b1_faces_nb.py SLAB.npy OUTPREFIX [THR] : same output as b0_faces.py (air->papyrus passages `up`, papyrus->air passages `dn`, depth relative to the
centre plane, sub-voxel by linear interpolation at THR, lateral Gaussian 1 px), compiled and parallel.  Writes OUTPREFIX_up.npy, OUTPREFIX_dn.npy (float16, K=20)."""
import sys, numpy as np, numba as nb
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
nb.set_num_threads(6)
@nb.njit(parallel=True)
def scan(S, thr, C, up, dn, r0):
    nd, h, W = S.shape; K = up.shape[0]
    for i in nb.prange(h):
        for j in range(W):
            ku = 0; kd = 0
            for d in range(nd - 1):
                a = S[d, i, j]; b = S[d + 1, i, j]
                if a < thr and b >= thr:
                    if ku < K:
                        den = b - a
                        if abs(den) < 1e-3: den = 1e-3
                        t = (thr - a) / den
                        if t < 0: t = 0.0
                        if t > 1: t = 1.0
                        up[ku, r0 + i, j] = d + t - C; ku += 1
                elif a >= thr and b < thr:
                    if kd < K:
                        den = b - a
                        if abs(den) < 1e-3: den = -1e-3
                        t = (thr - a) / den
                        if t < 0: t = 0.0
                        if t > 1: t = 1.0
                        dn[kd, r0 + i, j] = d + t - C; kd += 1
T = np.load(sys.argv[1], mmap_mode='r'); out = sys.argv[2]; THR = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0; nd, H, W = T.shape; C = (nd - 1) // 2; K = 20
up = np.full((K, H, W), np.nan, np.float32); dn = np.full((K, H, W), np.nan, np.float32); B = 256
for r0 in range(0, H, B):
    S = ndi.gaussian_filter(np.asarray(T[:, r0:r0 + B]).astype(np.float32), (0.0, 1.0, 1.0)); scan(S, THR, C, up, dn, r0)
np.savez_compressed(out + "_faces.npz", up=up.astype(np.float16), dn=dn.astype(np.float16)); print("FACES_DONE", THR, "mean number of up faces", float(np.isfinite(up).sum(0).mean()), "columns with K up faces", int(np.isfinite(up[-1]).sum()))
