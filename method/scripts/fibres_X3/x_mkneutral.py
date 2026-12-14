"""x_mkneutral.py TAG NAME : private spec of the neutral review set of study fable0358_flanc2: the map of the examination image on the final joined mesh,
its variants, its procedure controls on the same mesh / window / tone, earlier surfaces of the same sheet, and the usual controls of the previous sets."""
import sys, json, os, numpy as np
sys.dont_write_bytecode = True
B = '/workdir/pommeret/ink0306/prix_out/fable0358_flanc2/'; M = B + 'maps/'; PO = '/workdir/pommeret/ink0306/prix_out/'
TAG, NAME = sys.argv[1], sys.argv[2]
P2 = PO + 'fable0358_2/maps/'; img = json.load(open(B + 'examen/%s.json' % NAME)); sz = json.load(open(B + 'private/%s_signs_zone.json' % TAG))
WIN = img['window_chart_px_y0_y1_x0_x1']; RR = {int(k): v['rect_chart_px_y0_y1_x0_x1'] for k, v in img['rows'].items()}
# no-model control: CT 1-2 voxels under the mesh (dark = dense)
cu = M + '%s_CT_under_surface.npz' % TAG
if not os.path.exists(cu):
    st = np.load(B + 'keep/%s_stack.npy' % TAG, mmap_mode='r'); v = np.load(B + 'keep/%s_meshchart.npz' % TAG)['valid']; ct = (np.asarray(st[13], np.float32) + np.asarray(st[14], np.float32)) / 2
    lo, hi = np.percentile(ct[v], [1.0, 99.5]); a = np.clip((ct - lo) / max(hi - lo, 1e-3), 0, 1); a[~v] = np.nan; np.savez_compressed(cu, array=a.astype(np.float16))
items = []
def add(role, label, src, **kw):
    if not os.path.exists(src): print('MISSING', src); return
    items.append(dict(role=role, label=label, source=src, **kw))
V = dict(valid_from=B + 'keep/%s_meshchart.npz' % TAG)
d = '%s = final mesh %s (W5 + flank of the fold, flattened with the continuity of the horizontal fibres, unmeasured hinge arcs cut out, non-flattenable patches removed, stack rendered from the tifxyz alone)' % (TAG, NAME)
c = M + '%s_cons_rv3tta.npz' % TAG
add('candidate', 'rv3 consensus (o0,-2,+2,r90), window of the examination image: ' + d, c, crop=WIN, **V)
add('candidate', 'rv3 consensus, whole mesh', c, **V)
add('candidate', 'rv3 single pass o0, window', M + '%s_rv3_o+00_reverse.npz' % TAG, crop=WIN, **V)
add('candidate_tone', 'rv3 consensus, window, steeper tone 0.30-0.62', c, crop=WIN, lo=0.30, hi=0.62, **V)
add('candidate_strict', 'rv3 MIN over 5 depths (-4..+4): a pixel is dark only if all five depths agree; window', M + '%s_min5_rv3.npz' % TAG, crop=WIN, **V)
add('candidate', 'tube384, window', M + '%s_tube_o+00_reverse.npz' % TAG, crop=WIN, **V)
add('candidate', 'u3d256, window', M + '%s_u3d_o+00_reverse.npz' % TAG, crop=WIN, **V)
add('candidate', 'TRACE, window', M + '%s_trace_o+00_reverse.npz' % TAG, crop=WIN, **V)
add('candidate', 'geometric mean of 4 models, window', M + '%s_geo4.npz' % TAG, crop=WIN, lo=0.15, hi=0.6, **V)
for r, (a, b, c_, d_) in sorted(RR.items()):
    add('candidate_zoom', 'rv3 consensus, strip of row %d over the whole window, zoom x1.5' % r, c, crop=[a - 70, b + 70, WIN[2], WIN[3]], zoom=1.5, **V)
# left part (upper limb of the fold and hinge): rows 3 and 4, zoom x2
xl = WIN[2]; xr = WIN[2] + 1500
for r in (3, 4):
    if r in RR:
        a, b = RR[r][0], RR[r][1]
        add('candidate_zoom', 'rv3 consensus, LEFT part of row %d (flank + hinge + first signs of W5), zoom x2' % r, c, crop=[a - 90, b + 90, xl, xr], zoom=2.0, **V)
        add('candidate_zoom', 'tube384, LEFT part of row %d, zoom x2' % r, M + '%s_tube_o+00_reverse.npz' % TAG, crop=[a - 90, b + 90, xl, xr], zoom=2.0, **V)
        add('negative_procedure', 'rv3 FORWARD, LEFT part of row %d, zoom x2' % r, M + '%s_rv3_o+00_forward.npz' % TAG, crop=[a - 90, b + 90, xl, xr], zoom=2.0, **V)
add('candidate', 'rv3 consensus displayed rotated by 90 degrees, window', c, crop=WIN, rot90=1, **V)
# the same sheet on the mesh X1 of fable0358_flanc (isometric flattening without the fibre condition): its own window and the left parts of rows 3 and 4
FL = PO + 'fable0358_flanc/'; j1 = json.load(open(FL + 'examen/PHerc0358_siteB_X1.json')); W1 = j1['window_chart_px_y0_y1_x0_x1']; R1 = {int(k): v['rect_chart_px_y0_y1_x0_x1'] for k, v in j1['rows'].items()}; V1 = dict(valid_from=FL + 'keep/XF_meshchart.npz')
add('same_sheet_other_chart', 'X1 final mesh (fable0358_flanc, no fibre condition) rv3 consensus, its examination window', FL + 'maps/XF_cons_rv3tta.npz', crop=W1, **V1)
for r in (3, 4):
    if r in R1: add('same_sheet_other_chart', 'X1 final mesh rv3 consensus, LEFT part of row %d, zoom x2 (flank signs tilted, below the row)' % r, FL + 'maps/XF_cons_rv3tta.npz', crop=[R1[r][0] - 90, R1[r][1] + 90, W1[2], W1[2] + 1500], zoom=2.0, **V1)
add('negative_procedure', 'X1 final mesh rv3 FORWARD, its examination window', FL + 'maps/XF_rv3_o+00_forward.npz', crop=W1, **V1)
# earlier surfaces of the same sheet
add('previous_surface', 'W6 rv3 consensus (study finale), whole mesh', PO + 'fable0358_finale/maps/W6_cons_rv3tta.npz', valid_from=PO + 'fable0358_finale/keep/W6_meshchart.npz')
add('previous_surface', 'WL rv3 consensus (study avantbeta), its 4 cm2 window', PO + 'fable0358_avantbeta/maps/WL_cons_rv3tta.npz', crop=[1332, 2945, 1133, 3946], valid_from=PO + 'fable0358_avantbeta/keep/WL_geom.npz')
# procedure controls on the final mesh: same window, same tone
add('negative_procedure', 'rv3 FORWARD (reversed depth order), single pass, window', M + '%s_rv3_o+00_forward.npz' % TAG, crop=WIN, **V)
add('negative_procedure', 'rv3 planes SHUFFLED, window', M + '%s_rv3_o+00_reverse_shuffle.npz' % TAG, crop=WIN, **V)
add('negative_procedure', 'rv3 consensus of 4 FORWARD passes, window', M + '%s_cons_rv3tta_FORWARD.npz' % TAG, crop=WIN, **V)
add('negative_procedure', 'rv3 consensus of 4 FORWARD passes, window, steeper tone 0.30-0.62 (control of the tone variant)', M + '%s_cons_rv3tta_FORWARD.npz' % TAG, crop=WIN, lo=0.30, hi=0.62, **V)
add('negative_procedure', 'tube384 FORWARD, window', M + '%s_tube_o+00_forward.npz' % TAG, crop=WIN, **V)
add('negative_procedure', 'u3d256 FORWARD, window', M + '%s_u3d_o+00_forward.npz' % TAG, crop=WIN, **V)
add('negative_procedure', 'rv3 FORWARD, whole mesh', M + '%s_rv3_o+00_forward.npz' % TAG, **V)
for r in (2, 3):
    if r in RR: a, b = RR[r][0], RR[r][1]; add('negative_procedure', 'rv3 FORWARD, strip of row %d, zoom x1.5' % r, M + '%s_rv3_o+00_forward.npz' % TAG, crop=[a - 70, b + 70, WIN[2], WIN[3]], zoom=1.5, **V)
add('negative_procedure', 'NHM face rv3 FORWARD', P2 + 'ctl_nhm_c001_rv3_o+00_forward.npz')
add('negative_physical_input', 'CT 1-2 voxels under the mesh, no model (dark = dense), window', cu, crop=WIN, lo=0.1, hi=0.9, **V)
# anatomical negatives, hard control, positives (same as previous sets)
add('negative_anatomical', 'opposite wall of the NHM air pocket (nhm/c000) rv3 reverse', P2 + 'ctl_nhm_c000_rv3_o+00_reverse.npz')
add('negative_anatomical', 'large exposed face a003t11/c001 rv3 reverse (no response in survey)', P2 + 'ctl_a003t11_c001_rv3_o+00_reverse.npz')
add('negative_anatomical', 'large exposed face a004t12/c000 rv3 reverse (no response in survey)', P2 + 'ctl_a004t12_c000_rv3_o+00_reverse.npz')
add('hard_control_mass', 'hz2/c037 mass (passes automatic controls, no letter identity) rv3 reverse', P2 + 'ctl_hz2_c037_rv3_o+00_reverse.npz')
add('positive_known', 'NHM face (nhm/c001) rv3 reverse', P2 + 'ctl_nhm_c001_rv3_o+00_reverse.npz')
add('positive_known', 'NHM face tube reverse', P2 + 'ctl_nhm_c001_tube_o+00_reverse.npz')
add('positive_external', 'PHerc0841 known text, Reader V3 map from inkfond_sol', PO + 'inkfond_sol/maps/base_0841_w00.npz', key='prediction', crop=[2176, 3200, 2176, 3712], um=9.366)
add('positive_external', 'PHerc0306B prize line (to di auto haireton), Reader V3 map from inkfond_sol', PO + 'inkfond_sol/maps/base_0306B_final.npz', key='prediction', crop=[420, 1300, 480, 4720], um=8.64)
add('external_unannotated', 'PHerc0841 zone without annotated ink (probably contains ink; not a true negative)', PO + 'inkfond_sol/maps/base_0841_w00.npz', key='prediction', crop=[384, 1408, 1408, 2944], um=9.366)
os.makedirs(B + 'private', exist_ok=True); json.dump(dict(seed=358112, prefix='v', items=items), open(B + 'private/neutral_spec_PRIVATE.json', 'w'), indent=1); print(len(items), 'items')
