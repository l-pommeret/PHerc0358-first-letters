"""e0_look.py : X3 chart around the removed plate: labels, measured support, fold coordinates of the X3 positions, RB2 flank state."""
import sys, numpy as np
sys.dont_write_bytecode = True
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
PO = '/workdir/pommeret/ink0306/prix_out/'; V = '/dev/shm/pommeret_fable0358_x5/view/'
f = np.load(PO + 'fable0358_avantbeta/keep/FV_frame.npz'); o, tr, tc, n = [f[k].astype(np.float64) for k in ('o', 'tr', 'tc', 'n')]
g = np.load(PO + 'fable0358_flanc2/keep/X3_geom.npz'); Q = g['Q']; valid = g['valid']; src = g['src']; kind = g['kind']; sup = g['support']
mc = np.load(PO + 'fable0358_flanc2/keep/XG_meshchart.npz'); mv = mc['valid']; H, W = mv.shape
rem = np.load(PO + 'fable0358_flanc2/keep/PHerc0358_siteB_X3_removed.npy'); print('removed nodes', rem.sum(), rem.sum() * 16 * 9.362e-3 ** 2, 'mm2')
print('X3_geom valid mm2', valid.sum() * 9.362e-3 ** 2, 'mesh valid mm2', mv.sum() * 9.362e-3 ** 2, 'src counts', np.unique(src[valid], return_counts=True), 'kind', np.unique(kind[valid], return_counts=True))
y0, y1, x0, x1 = 1300, 3300, 1300, 2900
q = np.moveaxis(Q[:, y0:y1, x0:x1], 0, -1).astype(np.float64) - o; a = q @ tr; b = q @ n; c = q @ tc; v = valid[y0:y1, x0:x1]
for arr in (a, b, c): arr[~v] = np.nan
fig, ax = plt.subplots(2, 4, figsize=(28, 16))
ax[0, 0].imshow(src[y0:y1, x0:x1], cmap='tab10', vmin=0, vmax=9, extent=(x0, x1, y1, y0)); ax[0, 0].set_title('src (1 W5, 2 flank, 3 strip)')
ax[0, 1].imshow(kind[y0:y1, x0:x1], cmap='tab10', vmin=0, vmax=9, extent=(x0, x1, y1, y0)); ax[0, 1].set_title('kind')
ax[0, 2].imshow(sup[y0:y1, x0:x1].astype(int) + v, cmap='gray', extent=(x0, x1, y1, y0)); ax[0, 2].set_title('support (white) / valid (grey)')
ax[0, 3].imshow(mv[y0:y1, x0:x1].astype(int) + v, cmap='gray', extent=(x0, x1, y1, y0)); ax[0, 3].set_title('final mesh valid (white) / geom valid')
for k, (arr, nm) in enumerate(((a, 'a'), (b, 'b'), (c, 'c'))):
    im = ax[1, k].imshow(arr, cmap='turbo', extent=(x0, x1, y1, y0)); ax[1, k].set_title('fold coordinate ' + nm); plt.colorbar(im, ax=ax[1, k]); ax[1, k].contour(np.arange(x0, x1), np.arange(y0, y1), np.nan_to_num(arr, nan=-9999), levels=np.arange(-1000, 2000, 100), colors='k', linewidths=0.3)
ink = np.load(PO + 'fable0358_flanc2/maps/XG_cons_rv3tta.npz')['array']; ax[1, 3].imshow(ink[y0:y1, x0:x1], cmap='gray_r', vmin=0.2, vmax=0.7, extent=(x0, x1, y1, y0)); ax[1, 3].set_title('X3 consensus')
plt.tight_layout(); plt.savefig(V + 'e0_x3_hole.png', dpi=60); plt.close()
s = np.load(PO + 'fable0358_flanc/keep/RB2.npz'); A = s['A']; S = s['S']; cls = s['cls']; c0, c1, b0, b1 = s['grid']; print('RB2 grid', s['grid'], 'S mm2', S.sum() * 9.362e-3 ** 2, 'cls', np.unique(cls[S], return_counts=True))
fig, ax = plt.subplots(1, 3, figsize=(30, 14)); ext = (b0, b1, c1, c0)
im = ax[0].imshow(np.where(S, A, np.nan), cmap='turbo', extent=ext); plt.colorbar(im, ax=ax[0]); ax[0].set_title('RB2 a(c, b)'); ax[1].imshow(cls * S, cmap='tab10', vmin=0, vmax=9, extent=ext); ax[1].set_title('cls')
sl = np.gradient(np.where(S, A, np.nan), axis=1); im = ax[2].imshow(sl, cmap='coolwarm', vmin=-4, vmax=4, extent=ext); plt.colorbar(im, ax=ax[2]); ax[2].set_title('da/db')
for x in ax: x.set_xlim(-250, 1000); x.set_ylim(1100, -700)
plt.tight_layout(); plt.savefig(V + 'e0_rb2.png', dpi=60); plt.close()
