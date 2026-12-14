"""h2_holecmp.py : result of the edge-of-hole test for sign 6 on X5b.  Same window (y 1940-2700, x 1380-2080), same reader passes (Reader V3 at 0, -2, +2 voxels, mean of the three ; tube384 ; u3d256):
X5b as it is (void outside the surface: maps S6_* and XK_*) against X5b with the holes and a 70-px band beyond the edge filled with real CT (maps H6_*).
For the mark of sign 6 (connected part of the mean map above 0.5 that contains (x 1790 ; y 2300)): area, Dice, and the same numbers restricted to the pixels within 40 px of a filled pixel.
-> private/sign6_edge_of_hole_test_X5b.json"""
import numpy as np, json, sys
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
MM2 = 9.362e-3 ** 2; a, b, c, d = 1940, 2700, 1380, 2080; L = lambda t: np.nan_to_num(np.load('maps/%s.npz' % t)['array'].astype(np.float32), nan=0)
g = np.load('keep/H6_chart.npz'); fill = g['fill']; v = g['x5bvalid']; near = ndi.binary_dilation(fill, iterations=40) & v
A = np.mean([L('S6_rv3_o%+03d_reverse' % o) for o in (0, -2, 2)], 0); Bf = np.mean([L('H6_rv3_o%+03d_reverse' % o) for o in (0, -2, 2)], 0); out = {}
def mark(m):
    lab, n = ndi.label(m > 0.5); k = lab[2300 - a, 1790 - c]; return (lab == k) if k > 0 else np.zeros(m.shape, bool)
ma, mb = mark(A), mark(Bf); dice = lambda x, y: round(float(2 * (x & y).sum() / max(1, x.sum() + y.sum())), 3)
out['reader_v3_mean_of_3'] = dict(mark_mm2_void=round(float(ma.sum() * MM2), 2), mark_mm2_filled=round(float((mb & v).sum() * MM2), 2), mark_mm2_filled_including_filled_pixels=round(float(mb.sum() * MM2), 2), dice_on_surface=dice(ma, mb & v), corr_on_surface=round(float(np.corrcoef(A[v], Bf[v])[0, 1]), 4),
     near_holes=dict(px=int(near.sum()), mark_mm2_void=round(float((ma & near).sum() * MM2), 2), mark_mm2_filled=round(float((mb & near).sum() * MM2), 2), dice=dice(ma & near, mb & near), mean_abs_diff=round(float(np.abs(A - Bf)[near].mean()), 3), max_abs_diff=round(float(np.abs(A - Bf)[near].max()), 2)),
     far_from_holes_max_abs_diff=round(float(np.abs(A - Bf)[v & ~ndi.binary_dilation(fill, iterations=200)].max()), 3) if (v & ~ndi.binary_dilation(fill, iterations=200)).any() else None,
     response_on_filled_pixels=dict(mm2=round(float(fill.sum() * MM2), 2), gt05_mm2=round(float(((Bf > 0.5) & fill).sum() * MM2), 2), max=round(float(Bf[fill].max()), 2)), control_reversed_gt05_mm2_filled=round(float((L('H6_rv3_o+00_forward') > 0.5).sum() * MM2), 2))
for nm, t0, t1 in (('tube384', 'XK_tube_o+00_reverse', 'H6_tube_o+00_reverse'), ('u3d256', 'XK_u3d_o+00_reverse', 'H6_u3d_o+00_reverse')):
    x = L(t0)[a:b, c:d]; y = L(t1); mx, my = mark(x), mark(y); out[nm] = dict(mark_mm2_void=round(float(mx.sum() * MM2), 2), mark_mm2_filled=round(float((my & v).sum() * MM2), 2), dice_on_surface=dice(mx, my & v), near_holes_dice=dice(mx & near, my & near))
# the three holes nearest to the mark
lab, n = ndi.label(fill & ndi.binary_fill_holes(v)); holes = []
for i, sl in enumerate(ndi.find_objects(lab)):
    m = lab[sl] == i + 1
    if m.sum() < 60: continue
    ring = ndi.binary_dilation(lab == i + 1, iterations=25) & v; holes.append(dict(bbox_chart_y0_y1_x0_x1=[int(sl[0].start + a), int(sl[0].stop + a), int(sl[1].start + c), int(sl[1].stop + c)], mm2=round(float(m.sum() * MM2), 3), response_in_hole_filled_max=round(float(Bf[sl][m].max()), 2), response_in_hole_filled_gt05_share=round(float((Bf[sl][m] > 0.5).mean()), 2),
                                                                     mark_within_25px_mm2_void=round(float((ma & ring).sum() * MM2), 3), mark_within_25px_mm2_filled=round(float((mb & ring).sum() * MM2), 3), ring_mean_abs_diff=round(float(np.abs(A - Bf)[ring].mean()), 3)))
out['enclosed_holes'] = holes; json.dump(out, open('private/sign6_edge_of_hole_test_X5b.json', 'w'), indent=1); print(json.dumps(out, indent=1))
np.savez_compressed('keep/H6_cmp.npz', void=A.astype(np.float16), filled=Bf.astype(np.float16), fill=fill, valid=v)
