"""g0_patches.py : mask (X1 chart, 1 px/voxel) of the sizeable patches that the final X1 mesh of fable0358_flanc does not carry (non-flattenable patches: crumpled hinge,
border seams, the interpolated arcs of row 4). They are left out of the fibre measurement and of the first solve of f2_fibflat.py. Writes keep/X1_patches_excluded.npy."""
import numpy as np
from scipy import ndimage as ndi
F = '/workdir/pommeret/ink0306/prix_out/fable0358_flanc/'
g = np.load(F + 'keep/X1_geom.npz'); valid = g['valid']; H, W = valid.shape; xf = np.load(F + 'keep/XF_meshchart.npz')['valid']; XF = np.zeros((H, W), bool); XF[:xf.shape[0], :xf.shape[1]] = xf
notfinal = valid & ~XF; lab, n = ndi.label(ndi.binary_opening(notfinal, iterations=6)); sz = ndi.sum(notfinal, lab, range(1, n + 1)); big = np.isin(lab, 1 + np.nonzero(sz > 3000)[0]); big = ndi.binary_dilation(big, iterations=8) & valid
print('not in the final X1 mesh %.1f mm2 ; sizeable patches (opened 6 px, > 3000 px, dilated 8 px) %.1f mm2 in %d pieces' % (notfinal.sum() * 9.362e-3 ** 2, big.sum() * 9.362e-3 ** 2, (sz > 3000).sum()))
np.save('keep/X1_patches_excluded.npy', big)
