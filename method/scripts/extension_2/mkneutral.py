"""mkneutral.py : PRIVATE specification of the neutral review set (best results of this study mixed with their procedure controls, known positives and blank negatives)."""
import json, os, numpy as np
T0 = '/dev/shm/pommeret_fable0358_geom'; K = T0 + '/keep/'; Y0, X0 = -1500, -1600
it = []
def add(role, label, pref, suf, box, zoom=1.0, **kw):
    f = f'{K}{pref}_{suf}.npz'; assert os.path.exists(f), f; y0, y1, x0, x1 = box
    d = dict(role=role, label=label, source=f, crop=[y0 - Y0, y1 - Y0, x0 - X0, x1 - X0], zoom=zoom, chart_box_y0_y1_x0_x1=list(box)); d.update(kw); it.append(d)
CONS, R, INV, PER = 'cons_rv3tta', 'rv3_o+00_reverse', 'rv3_o+00_forward', 'rv3_o+00_reverse_shuffle'
# --- candidates on the supported surface (Gc) and their controls
C = json.load(open(T0 + '/tmp/neutral_boxes.json'))
for k, b in C['supported'].items():
    add('candidate_supported_surface', k + ', Reader V3 mean of 4 passes', 'Gc', CONS, b)
    add('control_inverted_order', k + ', Reader V3 inverted plane order', 'Gc', INV, b)
    add('control_permuted_planes', k + ', Reader V3 permuted planes', 'Gc', PER, b)
for k in C['depth']:
    add('candidate_depth_minus4', k + ', Reader V3 planes shifted by -4 voxels', 'Gc', 'rv3_o-04_reverse', C['supported'][k]); add('candidate_depth_plus4', k + ', Reader V3 planes shifted by +4 voxels', 'Gc', 'rv3_o+04_reverse', C['supported'][k])
add('candidate_whole_supported_surface', 'X5b + supported parts, Reader V3 mean of 4 passes, 1/3 scale', 'Gc', CONS, [-1400, 5100, -1500, 6900], zoom=1 / 3)
add('control_inverted_order', 'whole supported surface, inverted plane order, 1/3 scale', 'Gc', INV, [-1400, 5100, -1500, 6900], zoom=1 / 3)
# --- everything followed (not supported / carried parts included) and its controls
for k, b in C['everything'].items():
    add('everything_followed_lamella_not_proven', k + ', Reader V3 mean of 4 passes', 'Gx', CONS, b); add('control_inverted_order', k + ', inverted plane order', 'Gx', INV, b)
add('everything_followed_whole', 'everything followed, whole canvas, Reader V3, 1/4 scale', 'Gx', CONS, [-1500, 5200, -1600, 7000], zoom=0.25)
add('control_permuted_planes', 'everything followed, whole canvas, permuted planes, 1/4 scale', 'Gx', PER, [-1500, 5200, -1600, 7000], zoom=0.25)
# --- positives: the known rows on the old chart (maps of fable0358_x5b carried on the canvas)
add('positive_known_rows', 'X5b, window of the submission image', 'Gc', CONS, [1298, 3273, 1253, 4351], zoom=0.6)
add('positive_known_rows', 'X5b, row 2', 'Gc', CONS, [1350, 1950, 1700, 4700]); add('positive_known_rows', 'X5b, row 3', 'Gc', CONS, [2000, 2560, 1450, 4350]); add('positive_known_rows', 'X5b, row 1 right part', 'Gc', CONS, [650, 1300, 3300, 4500])
add('control_inverted_order', 'X5b, window of the submission image, inverted order', 'Gc', INV, [1298, 3273, 1253, 4351], zoom=0.6)
# --- blank negatives on the old chart
add('negative_interline', 'X5b, interline between rows 2 and 3', 'Gc', CONS, [1800, 2080, 1900, 4200]); add('negative_interline', 'X5b, interline between rows 3 and 4', 'Gc', CONS, [2470, 2760, 1700, 4200])
os.makedirs(T0 + '/private', exist_ok=True); json.dump(dict(prefix='g', seed=35821, items=it), open(T0 + '/private/neutral_spec_PRIVATE.json', 'w'), indent=1); print(len(it), 'items')
