"""z0_prep.py : per-pixel labels of the chart of X5b needed by x_zone.py (the zone script of fable0358_x5, unchanged): `support` (measured air->papyrus interface) and `src`
(1 lower limb W5, 2 flank, 3 hinge strip).  Unchanged pixels inherit the values of X5 (keep/X6_geom.npz of fable0358_x5) ; pixels of the re-flattened region take the value of
their source pixel ; in the corrected blocks and in the bay, `support` = the followed face was reached at that pixel (CT interface followed from the signs)."""
import numpy as np, sys
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
g = np.load('keep/X5b_geom.npz'); k = np.load('keep/XK_meshchart.npz'); V = k['valid']; H, W = V.shape; sx = g['srcx']; sy = g['srcy']; hs = g['hs']; bay = g['bay']
o = np.load('/dev/shm/pommeret_fable0358_x5/keep/X6_geom.npz'); sup0 = o['support'][:H, :W]; src0 = o['src'][:H, :W]; kind0 = o['kind'][:H, :W]
D = np.load('keep/DEV_100.npz'); hc = D['hc'].astype(np.float32); E = np.load('keep/E_chart.npz'); ET = np.load('keep/E_track.npz'); Y0, Y1, X0, X1 = E['win']; reach = np.isfinite(hc); rb = reach[Y0:Y1, X0:X1]; rb[E['fill']] = np.isfinite(ET['h07'])[E['fill']]
iy = np.clip(np.round(sy).astype(int), 0, H - 1); ix = np.clip(np.round(sx).astype(int), 0, W - 1)
sup = sup0[iy, ix]; cor = (np.abs(hs) > 1.0) | bay; sup = np.where(cor, reach[iy, ix], sup) & V
src = src0[iy, ix]; kind = kind0[iy, ix]; idx = ndi.distance_transform_edt(src0 == 0, return_distances=False, return_indices=True); srcn = src0[idx[0], idx[1]][iy, ix]; src = np.where(V & (src == 0), srcn, src); src[~V] = 0
print('support (measured interface): X5 %.1f mm2 -> X5b %.1f mm2 ; in the corrected blocks and the bay: %.2f of %.2f mm2' % (sup0.sum() * 9.362e-3 ** 2, sup.sum() * 9.362e-3 ** 2, (sup & cor).sum() * 9.362e-3 ** 2, (cor & V).sum() * 9.362e-3 ** 2))
np.savez_compressed('keep/XKs_geom.npz', support=sup, valid=V); np.savez_compressed('keep/XKs_labels.npz', src=src.astype(np.uint8), kind=kind.astype(np.uint8)); np.savez_compressed('keep/XK_corrmask.npz', cor=cor & V, bay=bay & V, moved2=(np.abs(hs) > 2) & V)
