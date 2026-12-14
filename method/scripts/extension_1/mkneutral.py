"""mkneutral.py : PRIVATE specification of the neutral review set (candidates of this study mixed with their procedure controls, known positives and blank negatives)."""
import json, os, numpy as np
T0 = '/dev/shm/pommeret_fable0358_deroule'; K = T0 + '/keep/'; Y0, X0 = -1500, -1600
it = []
def add(role, label, pref, suf, box, zoom=1.0, **kw):
    f = f'{K}{pref}_{suf}.npz'; assert os.path.exists(f), f; y0, y1, x0, x1 = box
    d = dict(role=role, label=label, source=f, crop=[y0 - Y0, y1 - Y0, x0 - X0, x1 - X0], zoom=zoom, chart_box_y0_y1_x0_x1=list(box)); d.update(kw); it.append(d)
CONS, R, INV, PER = 'cons_rv3tta', 'rv3_o+00_reverse', 'rv3_o+00_forward', 'rv3_o+00_reverse_shuffle'
# --- candidates on the certified surface (Gc) and their controls
C = {'row0_hasta_and_band': [-100, 750, 3000, 4300], 'row1_left_mark': [550, 1300, 1750, 2750], 'far_flank_rows2_3': [1350, 2550, -150, 950], 'row5_band_left': [3200, 3950, 1150, 2550], 'row5_6_right_lobe': [3050, 4350, 4150, 5250], 'right_margin_rows1_3': [600, 2500, 4400, 5400]}
for k, b in C.items():
    add('candidate_certified_surface', k + ', Reader V3 mean of 4 passes', 'Gc', CONS, b)
    add('control_inverted_order', k + ', Reader V3 inverted plane order', 'Gc', INV, b)
    add('control_permuted_planes', k + ', Reader V3 permuted planes', 'Gc', PER, b)
for k in ('row0_hasta_and_band', 'row1_left_mark', 'far_flank_rows2_3'):
    add('candidate_depth_minus4', k + ', Reader V3 planes shifted by -4 voxels', 'Gc', 'rv3_o-04_reverse', C[k]); add('candidate_depth_plus4', k + ', Reader V3 planes shifted by +4 voxels', 'Gc', 'rv3_o+04_reverse', C[k])
# --- whole certified surface, reduced
add('candidate_whole_certified_surface', 'X5b + linked parts, Reader V3 mean of 4 passes, 1/3 scale', 'Gc', CONS, [-600, 4500, -200, 5500], zoom=1 / 3)
add('control_inverted_order', 'whole certified surface, inverted plane order, 1/3 scale', 'Gc', INV, [-600, 4500, -200, 5500], zoom=1 / 3)
# --- exploration (lamella not certified) and its controls
E = {'explo_right_of_row1': [500, 1500, 5100, 6900], 'explo_top_row_m2': [-1350, -450, 3200, 4200], 'explo_left_rows0_1': [-50, 1150, 1450, 2650], 'explo_bottom_right': [3850, 4950, 3900, 5100], 'explo_far_left_rows1_3': [450, 2700, -1500, 300], 'explo_right_rows3_4': [2200, 3200, 5200, 6000]}
for k, b in E.items():
    add('exploration_uncertified_lamella', k + ', Reader V3 single pass', 'Gx', R, b); add('control_inverted_order', k + ', inverted plane order', 'Gx', INV, b)
for k in ('explo_right_of_row1', 'explo_top_row_m2'): add('control_permuted_planes', k + ', permuted planes', 'Gx', PER, E[k])
add('exploration_whole', 'exploration, whole canvas, Reader V3 single pass, 1/4 scale', 'Gx', R, [-1500, 5200, -1600, 7000], zoom=0.25)
# --- positives: the known rows on the old chart (maps of fable0358_x5b carried on the canvas)
add('positive_known_rows', 'X5b, window of the submission image', 'Gc', CONS, [1298, 3273, 1253, 4351], zoom=0.6)
add('positive_known_rows', 'X5b, row 2', 'Gc', CONS, [1350, 1950, 1700, 4700]); add('positive_known_rows', 'X5b, row 3', 'Gc', CONS, [2000, 2560, 1450, 4350]); add('positive_known_rows', 'X5b, row 1 right part', 'Gc', CONS, [650, 1300, 3300, 4500])
add('control_inverted_order', 'X5b, window of the submission image, inverted order', 'Gc', INV, [1298, 3273, 1253, 4351], zoom=0.6)
# --- blank negatives on the old chart
add('negative_interline', 'X5b, interline between rows 2 and 3', 'Gc', CONS, [1800, 2080, 1900, 4200]); add('negative_interline', 'X5b, interline between rows 3 and 4', 'Gc', CONS, [2470, 2760, 1700, 4200])
json.dump(dict(prefix='d', seed=35812, items=it), open(T0 + '/private/neutral_spec_PRIVATE.json', 'w'), indent=1); print(len(it), 'items')
