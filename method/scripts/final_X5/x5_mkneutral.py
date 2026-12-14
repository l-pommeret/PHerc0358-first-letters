"""x5_mkneutral.py TAG NAME : private spec of the neutral review set of study fable0358_x5: the map of the examination image on the final mesh X5 (plate under the bar of
row 2 and bottom of the fold at row 4 grafted), close views of the two grafted places, the same windows on the previous mesh X3 (with its holes) and on the local chart P1
of fable0358_plaque, the procedure controls on the same mesh / window / tone, the no-model control, and the usual controls of the previous sets."""
import sys, json, os, numpy as np
sys.dont_write_bytecode = True
B = '/dev/shm/pommeret_fable0358_x5/'; M = B + 'maps/'; PO = '/workdir/pommeret/ink0306/prix_out/'; AG = '/people/pommeret/vesuvius/agents/'
TAG, NAME = sys.argv[1], sys.argv[2]
P2 = PO + 'fable0358_2/maps/'; img = json.load(open(B + 'examen/%s.json' % NAME)); WIN = img['window_chart_px_y0_y1_x0_x1']; RR = {int(k): v['rect_chart_px_y0_y1_x0_x1'] for k, v in img['rows'].items()}
cu = M + '%s_CT_under_surface.npz' % TAG
if not os.path.exists(cu):
    st = np.load(B + 'keep/%s_stack.npy' % TAG, mmap_mode='r'); v = np.load(B + 'keep/%s_meshchart.npz' % TAG)['valid']; ct = (np.asarray(st[13], np.float32) + np.asarray(st[14], np.float32)) / 2
    lo, hi = np.percentile(ct[v], [1.0, 99.5]); a = np.clip((ct - lo) / max(hi - lo, 1e-3), 0, 1); a[~v] = np.nan; np.savez_compressed(cu, array=a.astype(np.float16))
items = []
def add(role, label, src, **kw):
    if not os.path.exists(src): print('MISSING', src); return
    items.append(dict(role=role, label=label, source=src, **kw))
V = dict(valid_from=B + 'keep/%s_meshchart.npz' % TAG); c = M + '%s_cons_rv3tta.npz' % TAG; fw = M + '%s_rv3_o+00_forward.npz' % TAG; sh = M + '%s_rv3_o+00_reverse_shuffle.npz' % TAG
R3 = [RR[3][0] - 110, RR[3][1] + 110, 1480, 2960]          # row 3 from the sign of the flank to the dotted stroke (the former plate lies between them)
R4 = [RR[4][0] - 110, RR[4][1] + 110, 1320, 3160]          # row 4 from the sign of the flank, across the bottom of the fold, to the first signs of the lower limb
IL = [1700, 2560, 1850, 2760]                              # the former plate (interline 2-3 and row 3)
d = '%s = final mesh %s' % (TAG, NAME)
add('candidate', 'rv3 consensus (o0,-2,+2,r90), window of the examination image: ' + d, c, crop=WIN, **V)
add('candidate', 'rv3 single pass o0, window', M + '%s_rv3_o+00_reverse.npz' % TAG, crop=WIN, **V)
add('candidate_tone', 'rv3 consensus, window, steeper tone 0.30-0.62', c, crop=WIN, lo=0.30, hi=0.62, **V)
add('candidate_strict', 'rv3 MIN over 5 depths (-4..+4), window', M + '%s_min5_rv3.npz' % TAG, crop=WIN, **V)
add('candidate', 'tube384, window', M + '%s_tube_o+00_reverse.npz' % TAG, crop=WIN, **V)
add('candidate', 'u3d256, window', M + '%s_u3d_o+00_reverse.npz' % TAG, crop=WIN, **V)
add('candidate', 'TRACE, window', M + '%s_trace_o+00_reverse.npz' % TAG, crop=WIN, **V)
add('candidate', 'geometric mean of 4 models, window', M + '%s_geo4.npz' % TAG, crop=WIN, lo=0.15, hi=0.6, **V)
add('candidate', 'rv3 consensus displayed rotated by 90 degrees, window', c, crop=WIN, rot90=1, **V)
for r, (a, b, c_, d_) in sorted(RR.items()):
    add('candidate_zoom', 'rv3 consensus, strip of row %d over the whole window, zoom x1.5' % r, c, crop=[a - 70, b + 70, WIN[2], WIN[3]], zoom=1.5, **V)
add('candidate_zoom', 'rv3 consensus, row 3 LEFT (flank sign - former plate - dotted stroke), zoom x2', c, crop=R3, zoom=2.0, **V)
add('candidate_zoom', 'u3d256, row 3 LEFT, zoom x2', M + '%s_u3d_o+00_reverse.npz' % TAG, crop=R3, zoom=2.0, **V)
add('candidate_zoom', 'geometric mean of 4 models, row 3 LEFT, zoom x2', M + '%s_geo4.npz' % TAG, crop=R3, zoom=2.0, lo=0.15, hi=0.6, **V)
add('candidate_zoom', 'rv3 MIN over 5 depths, row 3 LEFT, zoom x2', M + '%s_min5_rv3.npz' % TAG, crop=R3, zoom=2.0, **V)
add('candidate_zoom', 'rv3 consensus, former plate (interline 2-3 and row 3), zoom x2', c, crop=IL, zoom=2.0, **V)
add('candidate_zoom', 'rv3 consensus, row 4 LEFT (flank sign - grafted bottom of the fold - first signs of the lower limb), zoom x2', c, crop=R4, zoom=2.0, **V)
add('candidate_zoom', 'tube384, row 4 LEFT, zoom x2', M + '%s_tube_o+00_reverse.npz' % TAG, crop=R4, zoom=2.0, **V)
# previous mesh X3 (holes at the plate and at the bottom of the fold of row 4), same windows (X5 keeps the chart coordinates of X3 within a few pixels)
F2 = PO + 'fable0358_flanc2/'; V3 = dict(valid_from=F2 + 'keep/XG_meshchart.npz')
add('previous_surface', 'X3 (fable0358_flanc2) rv3 consensus, same window (plate and row-4 hinge not on the mesh)', F2 + 'maps/XG_cons_rv3tta.npz', crop=WIN, **V3)
add('previous_surface', 'X3 rv3 consensus, row 3 LEFT, zoom x2', F2 + 'maps/XG_cons_rv3tta.npz', crop=R3, zoom=2.0, **V3)
add('same_sheet_other_chart', 'P1 (fable0358_plaque, local chart of the plate, flattened alone) rv3 consensus, whole piece, zoom x2', AG + 'fable0358_plaque/maps/P1_cons_rv3tta.npz', valid_from=AG + 'fable0358_plaque/maps/P1_masks.npz', crop=[760, 1200, 250, 1480], zoom=2.0)
# procedure controls on the final mesh: same windows, same tone
add('negative_procedure', 'rv3 FORWARD (reversed depth order), single pass, window', fw, crop=WIN, **V)
add('negative_procedure', 'rv3 planes SHUFFLED, window', sh, crop=WIN, **V)
add('negative_procedure', 'rv3 consensus of 4 FORWARD passes, window', M + '%s_cons_rv3tta_FORWARD.npz' % TAG, crop=WIN, **V)
add('negative_procedure', 'rv3 consensus of 4 FORWARD passes, window, steeper tone 0.30-0.62', M + '%s_cons_rv3tta_FORWARD.npz' % TAG, crop=WIN, lo=0.30, hi=0.62, **V)
add('negative_procedure', 'tube384 FORWARD, window', M + '%s_tube_o+00_forward.npz' % TAG, crop=WIN, **V)
add('negative_procedure', 'u3d256 FORWARD, window', M + '%s_u3d_o+00_forward.npz' % TAG, crop=WIN, **V)
add('negative_procedure', 'rv3 FORWARD, row 3 LEFT, zoom x2', fw, crop=R3, zoom=2.0, **V)
add('negative_procedure', 'rv3 SHUFFLED, row 3 LEFT, zoom x2', sh, crop=R3, zoom=2.0, **V)
add('negative_procedure', 'u3d256 FORWARD, row 3 LEFT, zoom x2', M + '%s_u3d_o+00_forward.npz' % TAG, crop=R3, zoom=2.0, **V)
add('negative_procedure', 'rv3 FORWARD, former plate, zoom x2', fw, crop=IL, zoom=2.0, **V)
add('negative_procedure', 'rv3 FORWARD, row 4 LEFT, zoom x2', fw, crop=R4, zoom=2.0, **V)
add('negative_procedure', 'rv3 SHUFFLED, row 4 LEFT, zoom x2', sh, crop=R4, zoom=2.0, **V)
if 2 in RR: add('negative_procedure', 'rv3 FORWARD, strip of row 2, zoom x1.5', fw, crop=[RR[2][0] - 70, RR[2][1] + 70, WIN[2], WIN[3]], zoom=1.5, **V)
add('negative_procedure', 'NHM face rv3 FORWARD', P2 + 'ctl_nhm_c001_rv3_o+00_forward.npz')
add('negative_physical_input', 'CT 1-2 voxels under the mesh, no model (dark = dense), row 3 LEFT, zoom x2', cu, crop=R3, zoom=2.0, lo=0.1, hi=0.9, **V)
add('negative_physical_input', 'CT 1-2 voxels under the mesh, no model, row 4 LEFT, zoom x2', cu, crop=R4, zoom=2.0, lo=0.1, hi=0.9, **V)
# anatomical negatives, hard control, positives (same as previous sets)
add('negative_anatomical', 'opposite wall of the NHM air pocket (nhm/c000) rv3 reverse', P2 + 'ctl_nhm_c000_rv3_o+00_reverse.npz')
add('negative_anatomical', 'large exposed face a003t11/c001 rv3 reverse (no response in survey)', P2 + 'ctl_a003t11_c001_rv3_o+00_reverse.npz')
add('negative_anatomical', 'large exposed face a004t12/c000 rv3 reverse (no response in survey)', P2 + 'ctl_a004t12_c000_rv3_o+00_reverse.npz')
add('hard_control_mass', 'hz2/c037 mass (passes automatic controls, no letter identity) rv3 reverse', P2 + 'ctl_hz2_c037_rv3_o+00_reverse.npz')
add('positive_known', 'NHM face (nhm/c001) rv3 reverse', P2 + 'ctl_nhm_c001_rv3_o+00_reverse.npz')
add('positive_external', 'PHerc0841 known text, Reader V3 map from inkfond_sol', PO + 'inkfond_sol/maps/base_0841_w00.npz', key='prediction', crop=[2176, 3200, 2176, 3712], um=9.366)
add('positive_external', 'PHerc0306B prize line (to di auto haireton), Reader V3 map from inkfond_sol', PO + 'inkfond_sol/maps/base_0306B_final.npz', key='prediction', crop=[420, 1300, 480, 4720], um=8.64)
add('external_unannotated', 'PHerc0841 zone without annotated ink (probably contains ink; not a true negative)', PO + 'inkfond_sol/maps/base_0841_w00.npz', key='prediction', crop=[384, 1408, 1408, 2944], um=9.366)
os.makedirs(B + 'private', exist_ok=True); json.dump(dict(seed=358115, prefix='w', items=items), open(B + 'private/neutral_spec_PRIVATE.json', 'w'), indent=1); print(len(items), 'items')
