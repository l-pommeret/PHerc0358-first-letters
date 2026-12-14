"""s6_carry.py RECHART.npz SRC_geom.npz OUT_geom.npz : carries the graft labels of SRC to the chart of RECHART (output of f3_rechart.py run on SRC)."""
import sys, numpy as np
from scipy import ndimage as ndi
g = np.load(sys.argv[1]); s = np.load(sys.argv[2]); valid = g['valid']; sx = np.nan_to_num(g['srcx']); sy = np.nan_to_num(g['srcy'])
samp = lambda a_: np.where(valid, ndi.map_coordinates(a_.astype(np.float32), [sy, sx], order=0, mode='nearest'), 0)
graft = samp(s['graft']) > 0.5; out = {k: g[k] for k in ('Q', 'valid', 'support', 'src', 'kind')}
out.update(graft=graft, plate=samp(s['plate']) > 0.5, graft_label=samp(s['graft_label']).astype(np.uint8), graft_measured=samp(s['graft_measured']) > 0.5,
           graft_c=np.where(graft, samp(np.nan_to_num(s['graft_c'], nan=-9999.)), np.nan).astype(np.float32), graft_s=np.where(graft, samp(np.nan_to_num(s['graft_s'], nan=-9999.)), np.nan).astype(np.float32),
           x5a_x=np.where(valid, sx, np.nan).astype(np.float32), x5a_y=np.where(valid, sy, np.nan).astype(np.float32))
np.savez_compressed(sys.argv[3], **out); print('CARRY_DONE valid %.2f mm2 graft %.2f mm2 support %.2f mm2' % (valid.sum() * 9.362e-3 ** 2, graft.sum() * 9.362e-3 ** 2, out['support'].sum() * 9.362e-3 ** 2))
