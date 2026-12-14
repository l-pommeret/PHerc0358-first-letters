"""n2_spec_c.py : adds the images of X5c to the specification of the neutral review set written by n1_spec.py (PRIVATE).  Run after n1_spec.py, before neutral.py."""
import json, os, numpy as np, sys
sys.dont_write_bytecode = True
B = '/dev/shm/pommeret_fable0358_x5b/'; C = B + 'x5c/'; M = C + 'maps/'; NM = B + 'nmaps/'; X5M = '/workdir/pommeret/ink0306/prix_out/fable0358_x5/maps/'; OFF = X5M + 'XJ_cons_rv3tta.npz'
L = lambda p: np.load(p)['array'].astype(np.float32)
np.savez_compressed(NM + 'M13_min5.npz', array=np.nanmin(np.stack([L(M + 'M13_rv3_o%+03d_reverse.npz' % o) for o in (-4, -2, 0, 2, 4)]), 0).astype(np.float16))
if all(os.path.exists(M + 'VC25_%s.npz' % t) for t in ('rv3_o+00_reverse', 'rv3_o-02_reverse', 'rv3_o+02_reverse', 'rv3_o+00_reverse_r90', 'rv3_o-04_reverse', 'rv3_o+04_reverse')):
    np.savez_compressed(NM + 'VC25c_cons.npz', array=np.nanmean(np.stack([L(M + 'VC25_%s.npz' % t) for t in ('rv3_o+00_reverse', 'rv3_o-02_reverse', 'rv3_o+02_reverse', 'rv3_o+00_reverse_r90')]), 0).astype(np.float16))
    np.savez_compressed(NM + 'VC25c_min5.npz', array=np.nanmin(np.stack([L(M + 'VC25_rv3_o%+03d_reverse.npz' % o) for o in (-4, -2, 0, 2, 4)]), 0).astype(np.float16))
else:
    for f in ('VC25c_cons.npz', 'VC25c_min5.npz'):
        if os.path.exists(NM + f): os.remove(NM + f)
spec = json.load(open(B + 'private/neutral_spec_PRIVATE.json')); it = [x for x in spec['items'] if 'X5c' not in x['role'] and '/x5c/' not in x['source'] and 'M13' not in x['source'] and 'VC25c' not in x['source']]; n0 = len(it)
WIN = json.load(open('/workdir/pommeret/pherc0358-first-letters/soumission/final/PHerc0358_siteB_X5.json'))['window_chart_px_y0_y1_x0_x1']
R2L = [1340, 1960, 1380, 2950]; MC = [1340, 1690, 1640, 2140]; MW = [40, 390, 80, 580]      # MW: the same box in the arrays of the mark window (origin y 1300, x 1560)
def add(role, label, source, crop=None, zoom=1.0, **kw):
    if not os.path.exists(source): print('NOT YET AVAILABLE, left out:', label); return
    d = dict(role=role, label=label, source=source, zoom=zoom); d.update(kw)
    if crop: d['crop'] = crop
    it.append(d)
for t, lab in (('cons_rv3tta', 'Reader V3 mean of 4 passes (the image)'), ('min5_rv3', 'Reader V3 minimum over five depths'), ('u3d_o+00_reverse', 'u3d256')): add('candidate_window_X5c', 'X5c, window of the submission image, ' + lab, M + 'XK_%s.npz' % t, WIN, 1.0)
for t, lab in (('cons_rv3tta', 'mean of 4 passes'), ('min5_rv3', 'minimum over five depths')): add('candidate_row2_X5c', 'X5c, row 2 left half, ' + lab, M + 'XK_%s.npz' % t, R2L, 1.5)
add('row2_X5', 'X5, row 2 left half, official consensus map', OFF, R2L, 1.5)
for t, lab in (('cons_rv3tta', 'mean of 4 passes'), ('rv3_o+00_reverse', 'single pass'), ('tube_o+00_reverse', 'tube384'), ('u3d_o+00_reverse', 'u3d256'), ('trace_o+00_reverse', 'TRACE'), ('geo4', 'geometric mean of four readers')):
    add('candidate_mark13_X5c', 'mark at the left end of row 2 on X5c, ' + lab, M + 'XK_%s.npz' % t, MC, 2.0)
add('candidate_mark13_X5c', 'mark at the left end of row 2 on X5c, Reader V3 minimum from -4 to +4 voxels', NM + 'M13_min5.npz', MW, 2.0)
add('candidate_mark13_X5c', 'mark at the left end of row 2 on X5c, stack rendered by the official tool from the mesh alone, mean of 4 passes', NM + 'VC25c_cons.npz', MW, 2.0)
add('candidate_mark13_X5c', 'mark at the left end of row 2 on X5c, official-tool stack, minimum from -4 to +4', NM + 'VC25c_min5.npz', MW, 2.0)
for o in (-8, -4, 4, 8): add('other_depth_mark13_X5c', 'mark at the left end of row 2 on X5c, Reader V3 at %+d voxels' % o, M + 'M13_rv3_o%+03d_reverse.npz' % o, MW, 2.0)
add('same_place_on_X5', 'mark at the left end of row 2 on X5 (= X5b there): official consensus map', OFF, MC, 2.0); add('same_place_on_X5', 'mark at the left end of row 2 on X5: minimum over five depths', X5M + 'XJ_min5_rv3.npz', MC, 2.0); add('same_place_on_X5', 'mark at the left end of row 2 on X5: u3d256', X5M + 'XJ_u3d_o+00_reverse.npz', MC, 2.0)
add('other_reading_old_surface', 'mark at the left end of row 2 on X5b read 12 voxels above the mesh (level of the top of the ridge)', M + 'M13b_rv3_o-12_reverse.npz', MW, 2.0)
add('other_depth_mark13_X5c', 'mark at the left end of row 2 on X5c, Reader V3 14 voxels above the surface (level of the sheet above over the ridge)', M + 'M13_rv3_o-14_reverse.npz', MW, 2.0)
for t, lab in (('rv3_o+00_forward', 'reversed plane order'), ('rv3_o+00_reverse_shuffle', 'permuted planes'), ('rv3_o+04_forward', 'reversed order at +4'), ('rv3_o-04_forward', 'reversed order at -4')):
    add('negative_procedure', 'mark at the left end of row 2 on X5c, Reader V3 ' + lab, M + 'M13_%s.npz' % t, MW, 2.0)
add('negative_procedure', 'mark at the left end of row 2, official-tool stack of X5c, reversed order', M + 'VC25_rv3_o+00_forward.npz', MW, 2.0); add('negative_procedure', 'mark at the left end of row 2, official-tool stack of X5c, permuted planes', M + 'VC25_rv3_o+00_reverse_shuffle.npz', MW, 2.0)
add('negative_procedure', 'mark at the left end of row 2 on X5b read 12 voxels above the mesh, reversed order', M + 'M13b_rv3_o-12_forward.npz', MW, 2.0)
add('negative_procedure', 'X5c, window, Reader V3 reversed plane order', M + 'XK_rv3_o+00_forward.npz', WIN, 1.0); add('negative_procedure', 'X5c, window, Reader V3 permuted planes', M + 'XK_rv3_o+00_reverse_shuffle.npz', WIN, 1.0)
add('negative_procedure', 'X5c, row 2 left half, reversed order', M + 'XK_rv3_o+00_forward.npz', R2L, 1.5); add('negative_procedure', 'X5c, row 2 left half, permuted planes', M + 'XK_rv3_o+00_reverse_shuffle.npz', R2L, 1.5)
add('negative_interline', 'X5c, interline 1-2 above the left half of row 2 (holds the second ridge)', M + 'XK_cons_rv3tta.npz', [1300, 1440, 1560, 2600], 1.5)
if os.path.exists(B + 'keep/H6_cmp.npz'):
    z = np.load(B + 'keep/H6_cmp.npz'); a = z['filled'].astype(np.float32); a[~(z['valid'] | z['fill'])] = np.nan; np.savez_compressed(NM + 'H6_filled.npz', array=a.astype(np.float16)); a = z['void'].astype(np.float32); a[~z['valid']] = np.nan; np.savez_compressed(NM + 'H6_void.npz', array=a.astype(np.float16))
    add('edge_of_hole_test', 'sign 6 on X5b with the holes and the band beyond the mesh edge filled with real CT, mean of 3 passes', NM + 'H6_filled.npz', [100, 560, 40, 600], 2.0); add('edge_of_hole_test', 'sign 6 on X5b as it is, same 3 passes', NM + 'H6_void.npz', [100, 560, 40, 600], 2.0)
spec['items'] = it; json.dump(spec, open(B + 'private/neutral_spec_PRIVATE.json', 'w'), indent=1); print(len(it), 'items ;', len(it) - n0, 'added for X5c'); from collections import Counter; print(Counter(i['role'] for i in it))
