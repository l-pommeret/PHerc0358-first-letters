"""v1_devfig.py DEV.npz OUT.png [y0 y1 x0 x1] : map of the depth of the followed face relative to the X5 mesh (blue = face above the mesh, red = below, white = not reached),
with the 0.5 contour of the image of X5 and the outline of the zone."""
import sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = np.load(sys.argv[1]); hc = D['hc'].astype(np.float32); out = sys.argv[2]
y0, y1, x0, x1 = (map(int, sys.argv[3:7]) if len(sys.argv) > 6 else (1300, 3300, 1250, 4400))
cons = np.nan_to_num(np.load('/dev/shm/pommeret_fable0358_x5/maps/XJ_cons_rv3tta.npz')['array'].astype(np.float32), nan=0)
z = json.load(open('/dev/shm/pommeret_fable0358_x5/private/XJ_signs_zone.json'))['zone']['vertices_yx']; z = np.array(z + [z[0]])
valid = np.load('keep/A_chart.npz')['valid']
fig, ax = plt.subplots(figsize=((x1 - x0) / 160, (y1 - y0) / 160), dpi=100)
bg = np.where(valid[y0:y1, x0:x1], 0.75, 0.45); ax.imshow(bg, cmap='gray', vmin=0, vmax=1, extent=(x0, x1, y1, y0))
im = ax.imshow(np.ma.masked_invalid(hc[y0:y1, x0:x1]), cmap='RdBu_r', vmin=-15, vmax=15, extent=(x0, x1, y1, y0), interpolation='nearest')
ax.contour(np.arange(x0, x1), np.arange(y0, y1), cons[y0:y1, x0:x1], [0.5], colors='k', linewidths=0.7); ax.plot(z[:, 1], z[:, 0], color='g', lw=1)
ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); plt.colorbar(im, ax=ax, fraction=0.02, label='depth of the followed face relative to X5 (voxels; + = under the mesh)')
plt.tight_layout(); plt.savefig(out); print('saved', out)
