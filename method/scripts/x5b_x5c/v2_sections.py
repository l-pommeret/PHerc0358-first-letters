"""v2_sections.py OUT.png yc xc [half=260] [DEV.npz] : CT sections of the slab straightened on X5 through (yc, xc): 3 along x (rows yc-40, yc, yc+40) and 3 along y (columns xc-40, xc, xc+40).
Depth vertical (air on top), the X5 mesh is the horizontal line at 0 ; dots: the face followed from the signs (consensus)."""
import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
out = sys.argv[1]; yc, xc = int(sys.argv[2]), int(sys.argv[3]); half = int(sys.argv[4]) if len(sys.argv) > 4 else 260; dev = sys.argv[5] if len(sys.argv) > 5 else 'keep/DEV_100.npz'
T = np.load('keep/A_thick.npy', mmap_mode='r'); nd, H, W = T.shape; C = nd // 2; hc = np.load(dev)['hc'].astype(np.float32); Z = 40
extra = np.load(sys.argv[6])['hs'] if len(sys.argv) > 6 else None
fig, axs = plt.subplots(6, 1, figsize=(2 * half / 45, 6 * 2 * Z / 45 + 2), dpi=100)
for i, off in enumerate((-40, 0, 40)):
    y = yc + off; xa, xb = max(0, xc - half), min(W, xc + half); s = np.asarray(T[C - Z:C + Z + 1, y, xa:xb]); ax = axs[i]
    ax.imshow(s, cmap='gray', vmin=30, vmax=200, extent=(xa, xb, Z + .5, -Z - .5), aspect='equal'); ax.axhline(0, color='r', lw=0.6); ax.plot(np.arange(xa, xb), hc[y, xa:xb], '.', color='cyan', ms=1.5)
    if extra is not None: ax.plot(np.arange(xa, xb), extra[y, xa:xb], '-', color='yellow', lw=0.6)
    ax.set_ylabel('y=%d' % y); ax.set_ylim(Z, -Z)
for i, off in enumerate((-40, 0, 40)):
    x = xc + off; ya, yb = max(0, yc - half), min(H, yc + half); s = np.asarray(T[C - Z:C + Z + 1, ya:yb, x]); ax = axs[3 + i]
    ax.imshow(s, cmap='gray', vmin=30, vmax=200, extent=(ya, yb, Z + .5, -Z - .5), aspect='equal'); ax.axhline(0, color='r', lw=0.6); ax.plot(np.arange(ya, yb), hc[ya:yb, x], '.', color='cyan', ms=1.5)
    if extra is not None: ax.plot(np.arange(ya, yb), extra[ya:yb, x], '-', color='yellow', lw=0.6)
    ax.set_ylabel('x=%d' % x); ax.set_ylim(Z, -Z)
plt.tight_layout(); plt.savefig(out); print('saved', out)
