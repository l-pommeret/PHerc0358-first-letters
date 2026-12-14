"""A2state.py TAG SRC_STATE.npz : result of stageA (node grid) -> state on the window canvas at 1 px/voxel, in the format of the reading chain (mkchart.py):
P, S, cls (0 X5b, 2 locked air face, 3 locked joint, 4 carried by the layering), it (0 X5b, 1 new), win, sgn + gr (bridge width needed to reach X5b), lockedmask.
X5b keeps its own positions bit for bit ; the new part is P = guide - (h - half) N, bilinear between the nodes."""
import sys; sys.dont_write_bytecode = True
from pile import *
tag = sys.argv[1]; s = np.load(sys.argv[2]); S0 = s['S'] & (s['it'] == 0); P0 = s['P']; H, W = S0.shape; A = np.load(f'{T0}/keep/A_{tag}.npz'); half = int(A['half']); stg = 2
hfin = A['hfin']; cls = A['cls']; gr = A['gr']; known = (cls > 0) & np.isfinite(hfin); Pn = A['Pg'] - (np.where(known, hfin, half)[None] - half) * A['N']
idx = ndi.distance_transform_edt(~known, return_distances=False, return_indices=True); Pn = Pn[:, idx[0], idx[1]]
yy, xx = np.meshgrid(np.arange(H, dtype=np.float32) / stg, np.arange(W, dtype=np.float32) / stg, indexing='ij')
kup = ndi.map_coordinates(known.astype(np.float32), [yy, xx], order=1, mode='nearest') > 0.999
P = np.stack([ndi.map_coordinates(Pn[c], [yy, xx], order=1, mode='nearest') for c in range(3)]).astype(np.float32)
iy = np.clip(np.round(yy).astype(int), 0, cls.shape[0] - 1); ix = np.clip(np.round(xx).astype(int), 0, cls.shape[1] - 1); c_up = cls[iy, ix]; g_up = gr[iy, ix]
S = (kup & (c_up >= 2)) | S0; P[:, S0] = P0[:, S0]; P[:, ~S] = np.nan
clsf = np.where(S0, 0, np.where(S, np.maximum(c_up, 2), 0)).astype(np.uint8); it = np.where(S & ~S0, 1, 0).astype(np.int16)
np.savez(f'{T0}/keep/{tag}_state.npz', P=P, S=S, cls=clsf, it=it, win=s['win'], sgn=s['sgn'], gr=np.where(S & ~S0, g_up, 0).astype(np.int16))
print('state', tag, 'X5b %.1f mm2 ; new: locked air %.1f, joint %.1f, carried %.1f mm2' % (S0.sum() * MM2, (clsf == 2).sum() * MM2, (clsf == 3).sum() * MM2, (clsf == 4).sum() * MM2))
