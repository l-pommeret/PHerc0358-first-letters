"""n1_spec.py : specification of the neutral review set (PRIVATE). Candidates on X5b, the same places on X5, the stack of the official tool, other readers, other depths,
procedure negatives (reversed order, permuted planes), interlines, the exploration variant and its negatives, anatomical negatives and positives of the earlier sets."""
import json, os, numpy as np, sys
sys.dont_write_bytecode = True
B = '/dev/shm/pommeret_fable0358_x5b/'; M = B + 'maps/'; EX = B + 'explo/maps/'; NM = B + 'nmaps/'; os.makedirs(NM, exist_ok=True)
OFF = '/workdir/pommeret/ink0306/prix_out/fable0358_x5/maps/XJ_cons_rv3tta.npz'; X5M = '/workdir/pommeret/ink0306/prix_out/fable0358_x5/maps/'
L = lambda p: np.load(p)['array'].astype(np.float32)
# derived maps
vc = [np.pad(L(M + 'VC25_%s.npz' % t), ((0, 0), (0, 0))) for t in ('rv3_o+00_reverse', 'rv3_o-02_reverse', 'rv3_o+02_reverse', 'rv3_o+00_reverse_r90')]; np.savez_compressed(NM + 'VC25_cons.npz', array=np.nanmean(np.stack(vc), 0).astype(np.float16))
np.savez_compressed(NM + 'VC25_min5.npz', array=np.nanmin(np.stack([L(M + 'VC25_rv3_o%+03d_reverse.npz' % o) for o in (-4, -2, 0, 2, 4)]), 0).astype(np.float16))
np.savez_compressed(NM + 'S6_min5.npz', array=np.nanmin(np.stack([L(M + 'S6_rv3_o%+03d_reverse.npz' % o) for o in (-4, -2, 0, 2, 4)]), 0).astype(np.float16))
WIN = json.load(open('/workdir/pommeret/pherc0358-first-letters/soumission/final/PHerc0358_siteB_X5.json'))['window_chart_px_y0_y1_x0_x1']
R3L = [1950, 2600, 1380, 2950]; R3 = [1950, 2600, 1380, 4300]; R4L = [2650, 3250, 1300, 2950]; S6C = [2040, 2500, 1420, 1980]; S6W = [100, 560, 40, 600]   # S6W: the same box in the sign-6 window arrays (origin y 1940, x 1380)
it = []
def add(role, label, source, crop=None, zoom=1.0, **kw):
    assert os.path.exists(source), source; d = dict(role=role, label=label, source=source, zoom=zoom); d.update(kw)
    if crop: d['crop'] = crop
    it.append(d)
# --- X5b, window of the submission image
for t, lab in (('cons_rv3tta', 'Reader V3 mean of 4 passes (the image)'), ('rv3_o+00_reverse', 'Reader V3 single pass'), ('min5_rv3', 'Reader V3 minimum over five depths'), ('tube_o+00_reverse', 'tube384'), ('u3d_o+00_reverse', 'u3d256'), ('trace_o+00_reverse', 'TRACE'), ('geo4', 'geometric mean of four readers')):
    add('candidate_window_X5b', 'X5b, window of the submission image, ' + lab, M + 'XK_%s.npz' % t, WIN, 1.0)
add('window_X5', 'X5, window of the submission image, official consensus map', OFF, WIN, 1.0)
add('window_X5', 'X5, window of the submission image, minimum over five depths', X5M + 'XJ_min5_rv3.npz', WIN, 1.0)
# --- rows
for t, lab in (('cons_rv3tta', 'mean of 4 passes'), ('min5_rv3', 'minimum over five depths')):
    add('candidate_row3_X5b', 'X5b, row 3 left half, ' + lab, M + 'XK_%s.npz' % t, R3L, 1.5)
add('row3_X5', 'X5, row 3 left half, official consensus map', OFF, R3L, 1.5)
add('candidate_row3_X5b', 'X5b, row 3 whole, mean of 4 passes', M + 'XK_cons_rv3tta.npz', R3, 1.0); add('row3_X5', 'X5, row 3 whole, official consensus map', OFF, R3, 1.0)
add('candidate_row4_X5b', 'X5b, row 4 left half, mean of 4 passes', M + 'XK_cons_rv3tta.npz', R4L, 1.5); add('row4_X5', 'X5, row 4 left half, official consensus map', OFF, R4L, 1.5)
# --- sign 6 enlarged
for t, lab in (('cons_rv3tta', 'mean of 4 passes'), ('rv3_o+00_reverse', 'single pass'), ('tube_o+00_reverse', 'tube384'), ('u3d_o+00_reverse', 'u3d256'), ('trace_o+00_reverse', 'TRACE'), ('geo4', 'geometric mean of four readers')):
    add('candidate_sign6_X5b', 'sign 6 on X5b, ' + lab, M + 'XK_%s.npz' % t, S6C, 2.0)
add('candidate_sign6_X5b', 'sign 6 on X5b, Reader V3 minimum from -4 to +4 voxels', NM + 'S6_min5.npz', S6W, 2.0)
add('candidate_sign6_X5b', 'sign 6 on X5b, stack rendered by the official tool from the mesh alone, mean of 4 passes', NM + 'VC25_cons.npz', S6W, 2.0)
add('candidate_sign6_X5b', 'sign 6 on X5b, official-tool stack, minimum from -4 to +4', NM + 'VC25_min5.npz', S6W, 2.0)
for o in (-8, -4, 4, 8): add('other_depth_sign6_X5b', 'sign 6 on X5b, Reader V3 at %+d voxels' % o, M + 'S6_rv3_o%+03d_reverse.npz' % o, S6W, 2.0)
add('same_place_on_X5', 'sign 6 on X5: official consensus map', OFF, S6C, 2.0); add('same_place_on_X5', 'sign 6 on X5: minimum over five depths', X5M + 'XJ_min5_rv3.npz', S6C, 2.0); add('same_place_on_X5', 'sign 6 on X5: u3d256', X5M + 'XJ_u3d_o+00_reverse.npz', S6C, 2.0)
# --- procedure negatives
for t, lab in (('rv3_o+00_forward', 'Reader V3 reversed plane order'), ('rv3_o+00_reverse_shuffle', 'Reader V3 permuted planes'), ('cons_rv3tta_FORWARD', 'Reader V3 reversed order, mean of 4 passes'), ('tube_o+00_forward', 'tube384 reversed order'), ('u3d_o+00_forward', 'u3d256 reversed order'), ('trace_o+00_forward', 'TRACE reversed order')):
    add('negative_procedure', 'X5b, window, ' + lab, M + 'XK_%s.npz' % t, WIN, 1.0)
for t, lab in (('rv3_o+00_forward', 'reversed plane order'), ('rv3_o+00_reverse_shuffle', 'permuted planes'), ('rv3_o+04_forward', 'reversed order at +4'), ('rv3_o-04_forward', 'reversed order at -4')):
    add('negative_procedure', 'sign 6 on X5b, Reader V3 ' + lab, M + 'S6_%s.npz' % t, S6W, 2.0)
add('negative_procedure', 'sign 6, official-tool stack, reversed order', M + 'VC25_rv3_o+00_forward.npz', S6W, 2.0); add('negative_procedure', 'sign 6, official-tool stack, permuted planes', M + 'VC25_rv3_o+00_reverse_shuffle.npz', S6W, 2.0)
add('negative_procedure', 'X5b, row 3 left half, reversed order', M + 'XK_rv3_o+00_forward.npz', R3L, 1.5); add('negative_procedure', 'X5b, row 3 left half, permuted planes', M + 'XK_rv3_o+00_reverse_shuffle.npz', R3L, 1.5)
add('negative_procedure', 'X5, window, reversed order (official control)', X5M + 'XJ_rv3_o+00_forward.npz', WIN, 1.0)
# --- interlines and the added surface
add('negative_interline', 'X5b, interline 2-3', M + 'XK_cons_rv3tta.npz', [1790, 2060, 2700, 4200], 1.0)
add('negative_interline', 'X5b, interline 3-4 inside the corrected block (below sign 6)', M + 'XK_cons_rv3tta.npz', [2440, 2700, 1440, 1900], 2.0)
add('added_surface', 'X5b, surface added left of sign 6 (the bay) and its surroundings', M + 'XK_cons_rv3tta.npz', [2180, 2640, 1330, 1640], 2.0)
# --- exploration variant (candidate blocks that are NOT corrected in X5b, read on the followed face; not re-flattened)
if os.path.exists(EX + 'XE_rv3_o+00_reverse.npz'):
    c = np.nanmean(np.stack([L(EX + 'XE_%s.npz' % t) for t in ('rv3_o+00_reverse', 'rv3_o-02_reverse', 'rv3_o+02_reverse', 'rv3_o+00_reverse_r90')]), 0); np.savez_compressed(NM + 'XE_cons.npz', array=c.astype(np.float16))
    np.savez_compressed(NM + 'XE_min5.npz', array=np.nanmin(np.stack([L(EX + 'XE_rv3_o%+03d_reverse.npz' % o) for o in (-4, -2, 0, 2, 4)]), 0).astype(np.float16))
    for nm, crop, zz in (('row 3 left half', R3L, 1.5), ('row 1 left end', [760, 1260, 1380, 2100], 1.5), ('row 3 between the two central signs', [1950, 2600, 2850, 3600], 1.5), ('row 4 left half', R4L, 1.5), ('row 1 middle', [760, 1300, 3100, 3700], 1.5)):
        add('exploration_candidate', 'EXPLORATION (uncorrected candidate blocks read on the followed face), ' + nm + ', mean of 4 passes', NM + 'XE_cons.npz', crop, zz)
        add('exploration_same_place_X5', 'X5, ' + nm + ', official consensus map', OFF, crop, zz)
        add('negative_procedure', 'EXPLORATION, ' + nm + ', reversed order', EX + 'XE_rv3_o+00_forward.npz', crop, zz)
    add('exploration_candidate', 'EXPLORATION, row 3 left half, minimum over five depths', NM + 'XE_min5.npz', R3L, 1.5); add('exploration_candidate', 'EXPLORATION, row 3 left half, u3d256', EX + 'XE_u3d_o+00_reverse.npz', R3L, 1.5)
    add('negative_procedure', 'EXPLORATION, row 3 left half, permuted planes', EX + 'XE_rv3_o+00_reverse_shuffle.npz', R3L, 1.5)
# --- anatomical negatives and positives of the earlier sets
A = json.load(open('/workdir/pommeret/ink0306/prix_out/fable0358_audit/private/neutral_spec_PRIVATE.json'))['items']; n0 = len(it)
for x in A:
    if x['role'] in ('negative_anatomical', 'hard_control_mass', 'positive_known', 'positive_external', 'external_unannotated') or x['label'].startswith('NHM face rv3 FORWARD'):
        if os.path.exists(x['source']): it.append(x)
        else: print('missing earlier control', x['source'])
json.dump(dict(seed=35811, prefix='q', items=it), open(B + 'private/neutral_spec_PRIVATE.json', 'w'), indent=1); print(len(it), 'items', len(it) - n0, 'from the earlier sets'); from collections import Counter; print(Counter(i['role'] for i in it))
