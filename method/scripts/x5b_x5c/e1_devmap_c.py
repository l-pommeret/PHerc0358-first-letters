"""e1_devmap.py OUT.png [y0 y1 x0 x1] [title] : evidence figure. Depth of the air->papyrus face followed from the twelve numbered signs (median of the 12 seeds, CT only) relative to the mesh X5.
Red = the face is under the mesh, blue = above, light grey = on the mesh but not reached by the following (contact), dark grey = no surface. Black: 0.5 contour of the image of X5.
Green: outline of the zone of X5. Thick yellow: the parts corrected in X5c (script copied from e1_devmap.py, legend changed); yellow hatching: surface added in the bay."""
import sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
out = sys.argv[1]; y0, y1, x0, x1 = (map(int, sys.argv[2:6]) if len(sys.argv) > 5 else (1300, 3300, 1250, 4400)); title = sys.argv[6] if len(sys.argv) > 6 else ''
D = np.load('keep/DEV_100.npz'); hc = D['hc'].astype(np.float32); C = np.load('keep/COR_hs.npz'); w = C['w']; bay = C['bay']
cons = np.nan_to_num(np.load('/dev/shm/pommeret_fable0358_x5/maps/XJ_cons_rv3tta.npz')['array'].astype(np.float32), nan=0); z = json.load(open('/dev/shm/pommeret_fable0358_x5/private/XJ_signs_zone.json'))['zone']['vertices_yx']; z = np.array(z + [z[0]]); valid = np.load('keep/A_chart.npz')['valid']
sc = 150 if (x1 - x0) < 3500 else 330
fig, ax = plt.subplots(figsize=((x1 - x0) / sc + 1.6, (y1 - y0) / sc + 1.0), dpi=110)
ax.imshow(np.where(valid[y0:y1, x0:x1], 0.82, 0.45), cmap='gray', vmin=0, vmax=1, extent=(x0, x1, y1, y0)); im = ax.imshow(np.ma.masked_invalid(hc[y0:y1, x0:x1]), cmap='RdBu_r', vmin=-15, vmax=15, extent=(x0, x1, y1, y0), interpolation='nearest')
ax.contour(np.arange(x0, x1), np.arange(y0, y1), cons[y0:y1, x0:x1], [0.5], colors='k', linewidths=0.7); ax.plot(z[:, 1], z[:, 0], color='#1a8f3c', lw=1.2)
ax.contour(np.arange(x0, x1), np.arange(y0, y1), ((w > 0.5) & ~bay)[y0:y1, x0:x1].astype(float), [0.5], colors='#e0a800', linewidths=2.0); ax.contourf(np.arange(x0, x1), np.arange(y0, y1), bay[y0:y1, x0:x1].astype(float), [0.5, 1.5], colors='none', hatches=['////'])
ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_xlabel('x de la carte de X5 (px = voxel de 9,362 µm)'); ax.set_ylabel('y de la carte de X5')
cb = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label('profondeur de la face suivie par rapport au maillage X5 (voxels ; positif = sous le maillage)')
ax.set_title(title + '\nFace air → papyrus suivie depuis les douze signes (médiane de 12 graines, CT seul). Gris clair : sur le maillage, non atteinte (contact). Trait noir : contour à 0,5 de l\'image de X5.\nVert : zone de X5. Jaune épais : parties corrigées dans X5c (celles de X5b et les deux crêtes de la rangée 2) ; hachures : face ajoutée dans la baie.', fontsize=9, loc='left')
plt.tight_layout(); plt.savefig(out); print('saved', out)
