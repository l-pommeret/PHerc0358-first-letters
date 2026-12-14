"""s5_pass2.py IN_geom.npz OUT_prefix : masks for a second flattening pass started from the (now nearly isometric) chart IN: graft mask, patches excluded from the first solve."""
import sys, numpy as np
from scipy import ndimage as ndi
g = np.load(sys.argv[1]); valid = g['valid']; graft = g['graft']; mv = np.load('keep/X3_meshvalid.npy'); sx = np.nan_to_num(g['srcx']); sy = np.nan_to_num(g['srcy'])
# X3 mesh validity carried to this chart through the source coordinates (two levels of source charts are composed by the caller when needed)
src_mv = np.load(sys.argv[3]) if len(sys.argv) > 3 else mv
m = np.where(valid, ndi.map_coordinates(src_mv.astype(np.float32), [sy, sx], order=0, mode='nearest'), 0) > 0.5
ex = ndi.binary_dilation(valid & ~m & ~graft, iterations=8) & valid & ~graft; np.save(sys.argv[2] + '_excluded.npy', ex); np.save(sys.argv[2] + '_graft.npy', graft); np.save(sys.argv[2] + '_x3mesh.npy', m | graft)
print('pass-2 masks: excluded %.1f mm2, graft %.1f mm2' % (ex.sum() * 9.362e-3 ** 2, graft.sum() * 9.362e-3 ** 2))
