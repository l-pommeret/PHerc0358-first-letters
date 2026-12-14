"""g1_fix_source.py : source geometry of this study = snapped positions of X1 (fable0358_flanc/keep/X1_geom.npz) with the small fold of the X1 flattening corrected:
where the per-pixel positions differ by more than 3 voxels from the final, de-spiked X1 mesh (under the right end of the bar of row 2: 1 273 px, up to 690 voxels away),
plus a 10-px collar and the de-spiked nodes dilated by 8 px, the positions of the final X1 mesh are taken instead and the pixels are flagged as not measured.
Writes keep/X1c_geom.npz (Q, valid, support, fixed)."""
import numpy as np
from scipy import ndimage as ndi
F = '/workdir/pommeret/ink0306/prix_out/fable0358_flanc/'
g = np.load(F + 'keep/X1_geom.npz'); Q = g['Q'].astype(np.float32); valid = g['valid']; S = g['support']; H, W = valid.shape
x = np.load(F + 'keep/XF_meshchart.npz'); P = np.zeros_like(Q); P[:, :, :5093] = x['P']; V = np.zeros((H, W), bool); V[:, :5093] = x['valid']; d = np.linalg.norm(Q - P, axis=0); m = V & valid
spk = np.load(F + 'keep/PHerc0358_siteB_X1_despiked.npy'); big = np.kron(spk, np.ones((4, 4), bool))[:H, :W]; big = np.pad(big, ((0, H - big.shape[0]), (0, W - big.shape[1])))
fix = ndi.binary_dilation(m & (d > 3), iterations=10) & m; fix |= ndi.binary_dilation(big, iterations=8) & m
print('pixels > 3 voxels away from the final X1 mesh: %d ; replaced: %d (%.3f mm2)' % ((m & (d > 3)).sum(), fix.sum(), fix.sum() * 9.362e-3 ** 2))
Q[:, fix] = P[:, fix]; np.savez_compressed('keep/X1c_geom.npz', Q=Q, valid=valid, support=S & ~fix, fixed=fix)
