"""e1_cache.py : uncompressed working copies (in /dev/shm) of the X3 geometry and of its fold coordinates (a, b, c)."""
import sys, numpy as np
sys.dont_write_bytecode = True
PO = '/workdir/pommeret/ink0306/prix_out/'; K = '/dev/shm/pommeret_fable0358_x5/keep/'
f = np.load(PO + 'fable0358_avantbeta/keep/FV_frame.npz'); o, tr, tc, n = [f[k].astype(np.float64) for k in ('o', 'tr', 'tc', 'n')]
g = np.load(PO + 'fable0358_flanc2/keep/X3_geom.npz'); Q = g['Q'].astype(np.float32); valid = g['valid']
np.save(K + 'X3_Q.npy', Q); np.savez(K + 'X3_lab.npz', valid=valid, src=g['src'], kind=g['kind'], support=g['support'], srcx=g['srcx'], srcy=g['srcy'])
q = np.moveaxis(Q, 0, -1).astype(np.float64) - o; abc = np.stack([q @ tr, q @ n, q @ tc]).astype(np.float32); abc[:, ~valid] = np.nan; np.save(K + 'X3_abc.npy', abc)
mc = np.load(PO + 'fable0358_flanc2/keep/XG_meshchart.npz'); mv = np.zeros(valid.shape, bool); mv[:, :mc['valid'].shape[1]] = mc['valid']; np.save(K + 'X3_meshvalid.npy', mv)
print('cached', Q.shape, valid.sum(), mv.sum())
