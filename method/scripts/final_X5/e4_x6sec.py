"""e4_x6sec.py GEOM.npz OUT.png c1,c2,.. [a0,a1,b0,b1] : CT sections (fold frame) with the final surface: white = kept from X3, colours = grafted
(cyan: interface measured by the snap, yellow: not measured), for the plate (graft) and for the bottom of the fold at row 4 (graft4)."""
import sys, numpy as np
sys.dont_write_bytecode = True
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
PO = '/workdir/pommeret/ink0306/prix_out/'
fv = np.load(PO + 'fable0358_avantbeta/keep/FV.npy', mmap_mode='r'); A0, A1, B0, B1, C0, C1 = -1000, 200, -250, 950, -450, 1050
f = np.load(PO + 'fable0358_avantbeta/keep/FV_frame.npz'); o, tr, tc, n = [f[k].astype(np.float64) for k in ('o', 'tr', 'tc', 'n')]
g = np.load(sys.argv[1]); cs = [int(x) for x in sys.argv[3].split(',')]; win = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else [-1000, -450, -250, 80]
sub = (slice(1500, 3700), slice(1300, 3300)); Q = g['Q'][(slice(None),) + sub]; v = g['valid'][sub]; q = np.moveaxis(Q, 0, -1).astype(np.float64) - o; a = q @ tr; b = q @ n; c = q @ tc
gm = np.zeros(v.shape, bool); gr = np.zeros(v.shape, bool)
for k, mk in (('graft', 'graft_measured'), ('graft4', 'graft4_measured')):
    if k in g.files: gr |= g[k][sub]; gm |= g[mk][sub]
nn = len(cs); ncol = min(nn, 3); nrow = (nn + ncol - 1) // ncol; fig, ax = plt.subplots(nrow, ncol, figsize=(12 * ncol, 12 * nrow * (win[3] - win[2]) / (win[1] - win[0]) + 0.5), squeeze=False)
for k, cc in enumerate(cs):
    x = ax[k // ncol, k % ncol]; img = np.asarray(fv[cc - C0, win[2] - B0:win[3] - B0, win[0] - A0:win[1] - A0]); x.imshow(img, cmap='gray', vmin=40, vmax=200, extent=(win[0], win[1], win[2], win[3]), origin='lower', interpolation='nearest')
    sel = (np.abs(c - cc) < 0.6) & v
    for m_, col in ((~gr, 'white'), (gr & gm, 'cyan'), (gr & ~gm, 'yellow')): x.plot(a[sel & m_], b[sel & m_] + 4, '.', ms=1.3, color=col)
    x.set_xlim(win[0], win[1]); x.set_ylim(win[2], win[3]); x.set_title('c = %d : final surface drawn 4 voxels above its position (white: X3 ; cyan: grafted, measured ; yellow: grafted, guided)' % cc, fontsize=8)
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=70); plt.close()
