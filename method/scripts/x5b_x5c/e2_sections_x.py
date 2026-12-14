"""e2_sections.py OUT.png TITLE yc xc [half=230] : evidence figure. CT sections of the slab straightened on the mesh X5 through (yc, xc): three along x and three along y.
Depth vertical (air on top). Red line: the mesh X5 (depth 0). Cyan dots: the air->papyrus face followed from the twelve signs (CT only). Yellow line: the followed face as read by the exploration variant (script copied from e2_sections.py, legend changed)."""
import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
out, title = sys.argv[1], sys.argv[2]; yc, xc = int(sys.argv[3]), int(sys.argv[4]); half = int(sys.argv[5]) if len(sys.argv) > 5 else 230
T = np.load('keep/A_thick.npy', mmap_mode='r'); nd, H, W = T.shape; C = nd // 2; hc = np.load('keep/DEV_100.npz')['hc'].astype(np.float32); Z = 36; hs = np.load('keep/COR_hs.npz')['hs']; v = np.load('keep/A_chart.npz')['valid']
fig, axs = plt.subplots(6, 1, figsize=(11, 13.5), dpi=110)
for i, off in enumerate((-45, 0, 45)):
    y = yc + off; xa, xb = max(0, xc - half), min(W, xc + half); s = np.asarray(T[C - Z:C + Z + 1, y, xa:xb]); ax = axs[i]
    ax.imshow(s, cmap='gray', vmin=30, vmax=200, extent=(xa, xb, Z + .5, -Z - .5), aspect='auto'); ax.axhline(0, color='#e34948', lw=0.9); ax.plot(np.arange(xa, xb), hc[y, xa:xb], '.', color='#2fd0e0', ms=2.2)
    hh = np.where(v[y, xa:xb], hs[y, xa:xb], np.nan); ax.plot(np.arange(xa, xb), hh, '-', color='#ffd23f', lw=1.1); ax.set_ylabel('coupe le long de x\ny = %d\nprofondeur (voxels)' % y, fontsize=8); ax.set_ylim(Z, -Z); ax.tick_params(labelsize=7)
for i, off in enumerate((-45, 0, 45)):
    x = xc + off; ya, yb = max(0, yc - half), min(H, yc + half); s = np.asarray(T[C - Z:C + Z + 1, ya:yb, x]); ax = axs[3 + i]
    ax.imshow(s, cmap='gray', vmin=30, vmax=200, extent=(ya, yb, Z + .5, -Z - .5), aspect='auto'); ax.axhline(0, color='#e34948', lw=0.9); ax.plot(np.arange(ya, yb), hc[ya:yb, x], '.', color='#2fd0e0', ms=2.2)
    hh = np.where(v[ya:yb, x], hs[ya:yb, x], np.nan); ax.plot(np.arange(ya, yb), hh, '-', color='#ffd23f', lw=1.1); ax.set_ylabel('coupe le long de y\nx = %d\nprofondeur (voxels)' % x, fontsize=8); ax.set_ylim(Z, -Z); ax.tick_params(labelsize=7)
fig.suptitle(title + '\nCT redressé sur le maillage X5 (air en haut). Rouge : maillage X5. Points bleu clair : face air → papyrus suivie depuis les douze signes (CT seul).\nJaune : face suivie lue par la variante exploratoire (non retenue dans X5b ni X5c).', fontsize=9, x=0.01, ha='left')
plt.tight_layout(rect=(0, 0, 1, 0.96)); plt.savefig(out); print('saved', out)
