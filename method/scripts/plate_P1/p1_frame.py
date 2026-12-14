"""p1_frame.py : resample the native CT into the fold frame (a along row 3, b normal to the flat limb (air side), c down the columns),
write /dev/shm/.../FV.npy (axes c, b, a; uint8) + box, and the X3 surface points in that frame."""
import sys, os
sys.dont_write_bytecode = True
import numpy as np
from scipy import ndimage as ndi
D = '/dev/shm/pommeret_fable0358_plaque/'; PO = '/workdir/pommeret/ink0306/prix_out/'
f = np.load(PO + 'fable0358_avantbeta/keep/FV_frame.npz'); o, tr, tc, n = f['o'], f['tr'], f['tc'], f['n']
g = np.load(PO + 'fable0358_flanc2/keep/X3_geom.npz'); Q = g['Q']; valid = g['valid']; sup = g['support']; src = g['src']
M = np.load(D + 'plateM.npy'); H, W = M.shape
ys, xs = np.nonzero(valid[:H, :W]); q = Q[:, ys, xs].T - o
a = q @ tr; b = q @ n; c = q @ tc
inpl = M[ys, xs]
print('plate a', a[inpl].min(), a[inpl].max(), 'b', b[inpl].min(), b[inpl].max(), 'c', c[inpl].min(), c[inpl].max())
A0, A1, B0, B1, C0, C1 = -1000, 150, -220, 520, -560, 260
blk = np.load(D + 'blk.npy', mmap_mode='r'); bo = np.load(D + 'blk_origin.npy')
out = np.zeros((C1 - C0, B1 - B0, A1 - A0), np.uint8)
aa = np.arange(A0, A1, dtype=np.float32); bb = np.arange(B0, B1, dtype=np.float32)
blk = np.asarray(blk)
for i, cc in enumerate(range(C0, C1)):
    pts = o[:, None, None] + cc * tc[:, None, None] + bb[None, :, None] * n[:, None, None] + aa[None, None, :] * tr[:, None, None] - bo[:, None, None]
    out[i] = np.clip(ndi.map_coordinates(blk, pts, order=1, mode='constant', cval=0, prefilter=False) + .5, 0, 255)
np.save(D + 'FV.npy', out); np.save(D + 'FV_box.npy', np.array([A0, A1, B0, B1, C0, C1]))
sel = (a > A0) & (a < A1) & (b > B0) & (b < B1) & (c > C0) & (c < C1)
np.savez_compressed(D + 'X3_abc.npz', a=a[sel].astype('f4'), b=b[sel].astype('f4'), c=c[sel].astype('f4'), y=ys[sel].astype('i4'), x=xs[sel].astype('i4'), plate=inpl[sel], sup=sup[ys, xs][sel], src=src[ys, xs][sel])
print('done', out.shape, (out == 0).mean())
