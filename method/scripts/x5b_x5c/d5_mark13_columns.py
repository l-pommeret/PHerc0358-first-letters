"""d5_mark13_columns.py : the mark at the left end of row 2 on X5c, column by column (run in x5c/).  Is the part read on the ridge the ink of the ridge face, or the end of the thick stroke of the
sheet above that fable0358_rang2 found at about -9 voxels just right of it (x 1862-2038)?
Rows y 1462-1500 of the chart of X5 (source coordinates), columns of 10 px from x 1790 to 1960: shift of X5c with respect to X5, mean response of Reader V3 at -14 (level of the sheet above over the
ridge), -8, -4, 0, +4 (4 voxels inside the papyrus: the stroke of the sheet above, plateau -16..-2, cannot contribute there), +8 ; strict reading ; tube384 ; reversed-order control ; centroid of the
response above 0.5.  Also the area above 0.5 of each depth inside the search box of the mark.   -> private/mark13_columns_profile_X5c.json"""
import numpy as np, json
a, b, c, d = 1300, 1720, 1560, 2160; MM2 = 9.362e-3 ** 2
L = lambda t: np.nan_to_num(np.load('maps/M13_%s.npz' % t)['array'].astype(np.float32), nan=0)
offs = list(range(-16, 17, 2)); R = np.stack([L('rv3_o%+03d_reverse' % o) for o in offs]); g = np.load('keep/X5b_geom.npz'); hs = g['hs'][a:b, c:d]; sx = g['srcx'][a:b, c:d]; sy = g['srcy'][a:b, c:d]
X = lambda t: np.nan_to_num(np.load('maps/XK_%s.npz' % t)['array'].astype(np.float32))[a:b, c:d]; fw = X('rv3_o+00_forward'); tu = X('tube_o+00_reverse'); band = (sy >= 1462) & (sy < 1500); rows = []
for x0 in range(1790, 1960, 10):
    m = band & (sx >= x0) & (sx < x0 + 10)
    if m.sum() < 50: continue
    r = {o: float(R[i][m].mean()) for i, o in enumerate(offs)}; w = np.clip(np.array([r[o] for o in offs]) - 0.5, 0, None)
    rows.append(dict(x0=x0, x1=x0 + 10, shift_median=round(float(np.median(hs[m])), 1), response_by_depth={str(o): round(r[o], 2) for o in offs}, strict=round(float(R[[offs.index(o) for o in (-4, -2, 0, 2, 4)]].min(0)[m].mean()), 2),
                     tube384=round(float(tu[m].mean()), 2), reversed_control=round(float(fw[m].mean()), 2), centroid_of_response_above_0p5=round(float((w * np.array(offs)).sum() / w.sum()), 1) if w.sum() > 0 else None))
box = np.zeros(hs.shape, bool); box[1397 - a:1667 - a, 1700 - c:2105 - c] = True
out = dict(rows_y=[1462, 1500], columns=rows, area_gt05_in_the_search_box_by_depth_mm2={str(o): round(float(((R[i] > 0.5) & box).sum() * MM2), 2) for i, o in enumerate(offs)})
json.dump(out, open('private/mark13_columns_profile_X5c.json', 'w'), indent=1); print(out['area_gt05_in_the_search_box_by_depth_mm2'])
for r in rows: print(r['x0'], r['shift_median'], r['response_by_depth']['-14'], r['response_by_depth']['0'], r['response_by_depth']['4'], r['centroid_of_response_above_0p5'])
