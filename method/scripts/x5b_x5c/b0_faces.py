"""b0_faces.py [THR] [TAG] : every air->papyrus passage (top face of a lamella, going INTO the papyrus) and every papyrus->air passage (bottom face)
along the X5 normal, pixel by pixel, CT only (keep/A_thick.npy, the whole X5 chart).  Lateral Gaussian 1 px, none in depth; sub-voxel position by linear
interpolation at THR.  Writes keep/A_faces<TAG>.npz : up[k], dn[k] float16 (K,H,W) = depth of the k-th passage counted from the air side
(voxels from the mesh, negative = air side).  (b0_faces.py of fable0358_signe6 / fable0358_audit, whole chart.)"""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
THR = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0; TAG = sys.argv[2] if len(sys.argv) > 2 else ''
K = 20
T = np.load('keep/A_thick.npy', mmap_mode='r'); nd, H, W = T.shape; C = (nd - 1) // 2
up = np.full((K, H, W), np.nan, np.float16); dn = np.full((K, H, W), np.nan, np.float16)
B = 160
for r0 in range(0, H, B):
    S = ndi.gaussian_filter(np.asarray(T[:, r0:r0 + B]).astype(np.float32), (0.0, 1.0, 1.0)); h = S.shape[1]
    a = S[:-1]; b = S[1:]
    mu = (a < THR) & (b >= THR); md = (a >= THR) & (b < THR)
    den = b - a; den = np.where(np.abs(den) < 1e-3, 1e-3, den)
    pos = (np.arange(nd - 1, dtype=np.float32)[:, None, None] + np.clip((THR - a) / den, 0, 1) - C).astype(np.float32)
    for m, out in ((mu, up), (md, dn)):
        cnt = np.cumsum(m, 0, dtype=np.int16) - 1
        for k in range(K):
            sel = m & (cnt == k); has = sel.any(0)
            if not has.any(): break
            idx = sel.argmax(0); v = np.take_along_axis(pos, idx[None], 0)[0]
            o = out[k, r0:r0 + h]; o[has] = v[has].astype(np.float16)
np.save('keep/A_up%s.npy' % TAG, up); np.save('keep/A_dn%s.npy' % TAG, dn); print('FACES_DONE', THR, 'mean number of up faces', np.isfinite(up).sum(0).mean())
