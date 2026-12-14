"""mkneutral.py : private spec of the neutral review set of study fable0358_finale (final mesh W6, its controls, earlier surfaces, usual controls)."""
import sys, json, os
sys.dont_write_bytecode = True
B = '/workdir/pommeret/ink0306/prix_out/fable0358_finale/'; M = B + 'maps/'; PO = '/workdir/pommeret/ink0306/prix_out/'
P2 = PO + 'fable0358_2/maps/'; img = json.load(open(B + 'soumission_W6/final/PHerc0358_siteB_W6.json'))
WIN = img['window_chart_px_y0_y1_x0_x1']; RR = {int(k): v['rect_chart_px_y0_y1_x0_x1'] for k, v in img['rows'].items()}
items = []
def add(role, label, src, **kw):
    if not os.path.exists(src): print('MISSING', src); return
    items.append(dict(role=role, label=label, source=src, **kw))
V = dict(valid_from=B + 'keep/W6_meshchart.npz')
d6 = 'W6 = final mesh PHerc0358_siteB_W6 (W5 re-flattened in one piece with SLIM, border seams removed, stack rendered from the tifxyz alone)'
add('candidate', 'W6 rv3 consensus (o0,-2,+2,r90), window of the submission image: ' + d6, M + 'W6_cons_rv3tta.npz', crop=WIN, **V)
add('candidate', 'W6 rv3 consensus, whole mesh', M + 'W6_cons_rv3tta.npz', **V)
add('candidate', 'W6 rv3 single pass o0, window', M + 'W6_rv3_o+00_reverse.npz', crop=WIN, **V)
add('candidate_tone', 'W6 rv3 consensus, window, steeper tone 0.30-0.62', M + 'W6_cons_rv3tta.npz', crop=WIN, lo=0.30, hi=0.62, **V)
add('candidate_strict', 'W6 rv3 MIN over 5 depths (-4..+4): a pixel is dark only if all five depths agree; window', M + 'W6_min5_rv3.npz', crop=WIN, **V)
add('candidate_rejected_variant', 'W6 rv3 MAX over 5 depths (-4..+4), window. REJECTED by its controls (interlines 1.7 %, reversed order 1.6 %)', M + 'W6_max5_rv3.npz', crop=WIN, **V)
add('candidate', 'W6 tube384, window', M + 'W6_tube_o+00_reverse.npz', crop=WIN, **V)
add('candidate', 'W6 u3d256, window', M + 'W6_u3d_o+00_reverse.npz', crop=WIN, **V)
add('candidate', 'W6 TRACE, window', M + 'W6_trace_o+00_reverse.npz', crop=WIN, **V)
add('candidate', 'W6 geometric mean of 4 models, window', M + 'W6_geo4.npz', crop=WIN, lo=0.15, hi=0.6, **V)
for r, (a, b, c, d) in RR.items():
    add('candidate_zoom', 'W6 rv3 consensus, strip of row %d, zoom x1.5' % r, M + 'W6_cons_rv3tta.npz', crop=[a - 60, b + 60, WIN[2], WIN[3]], zoom=1.5, **V)
add('candidate', 'W6 rv3 consensus displayed rotated by 90 degrees, window', M + 'W6_cons_rv3tta.npz', crop=WIN, rot90=1, **V)
# previous surfaces of the same face
add('previous_surface', 'W5 rv3 consensus (study contact), its 4 cm2 window', PO + 'fable0358_contact/maps/W5_cons_rv3tta.npz', crop=[780, 2960, 650, 2740], valid_from=PO + 'fable0358_contact/keep/W5_geom.npz')
add('previous_surface', 'W2E rv3 consensus (study lettres), whole zone', PO + 'fable0358_lettres/maps/W2E_cons_rv3tta.npz')
add('previous_surface', 'W2 rv3 consensus (study gauche; surface of the draft submission), its 20 x 20 mm window', PO + 'fable0358_gauche/maps/Wv2_cons_rv3tta.npz', crop=[798, 2934, 572, 2708])
# negatives of procedure on the final mesh: same window, same tone
add('negative_procedure', 'W6 rv3 FORWARD (reversed depth order), single pass, window', M + 'W6_rv3_o+00_forward.npz', crop=WIN, **V)
add('negative_procedure', 'W6 rv3 planes SHUFFLED, window', M + 'W6_rv3_o+00_reverse_shuffle.npz', crop=WIN, **V)
add('negative_procedure', 'W6 rv3 consensus of 4 FORWARD passes, window', M + 'W6_cons_rv3tta_FORWARD.npz', crop=WIN, **V)
add('negative_procedure', 'W6 rv3 consensus of 4 FORWARD passes, window, steeper tone 0.30-0.62 (control of the tone variant)', M + 'W6_cons_rv3tta_FORWARD.npz', crop=WIN, lo=0.30, hi=0.62, **V)
add('negative_procedure', 'W6 rv3 MIN over 5 depths, FORWARD order, window (control of the strict variant)', M + 'W6_min5_rv3_FORWARD.npz', crop=WIN, **V)
add('negative_procedure', 'W6 rv3 MAX over 5 depths, FORWARD order, window (control of the rejected variant)', M + 'W6_max5_rv3_FORWARD.npz', crop=WIN, **V)
add('negative_procedure', 'W6 tube384 FORWARD, window', M + 'W6_tube_o+00_forward.npz', crop=WIN, **V)
add('negative_procedure', 'W6 rv3 FORWARD, whole mesh', M + 'W6_rv3_o+00_forward.npz', **V)
for r in (2, 3):
    a, b, c, d = RR[r]; add('negative_procedure', 'W6 rv3 FORWARD, strip of row %d, zoom x1.5' % r, M + 'W6_rv3_o+00_forward.npz', crop=[a - 60, b + 60, WIN[2], WIN[3]], zoom=1.5, **V)
add('negative_procedure', 'NHM face rv3 FORWARD', P2 + 'ctl_nhm_c001_rv3_o+00_forward.npz')
# negatives of the same face and of the physical input
add('negative_same_face', 'W6 rv3 consensus: part of the same face right of the rows and below row 2 (no row expected)', M + 'W6_cons_rv3tta.npz', crop=[1650, 3050, 2880, 3793], **V)
add('negative_physical_input', 'W6 CT 1-2 voxels under the mesh, no model (dark = dense), window', M + 'W6_CT_under_surface.npz', crop=WIN, lo=0.1, hi=0.9, **V)
# anatomical negatives, hard control, positives (same as previous lots)
add('negative_anatomical', 'opposite wall of the NHM air pocket (nhm/c000) rv3 reverse', P2 + 'ctl_nhm_c000_rv3_o+00_reverse.npz')
add('negative_anatomical', 'large exposed face a003t11/c001 rv3 reverse (no response in survey)', P2 + 'ctl_a003t11_c001_rv3_o+00_reverse.npz')
add('negative_anatomical', 'large exposed face a004t12/c000 rv3 reverse (no response in survey)', P2 + 'ctl_a004t12_c000_rv3_o+00_reverse.npz')
add('hard_control_mass', 'hz2/c037 mass (passes automatic controls, no letter identity) rv3 reverse', P2 + 'ctl_hz2_c037_rv3_o+00_reverse.npz')
add('positive_known', 'NHM face (nhm/c001) rv3 reverse', P2 + 'ctl_nhm_c001_rv3_o+00_reverse.npz')
add('positive_known', 'NHM face tube reverse', P2 + 'ctl_nhm_c001_tube_o+00_reverse.npz')
add('positive_external', 'PHerc0841 known text, Reader V3 map from inkfond_sol', PO + 'inkfond_sol/maps/base_0841_w00.npz', key='prediction', crop=[2176, 3200, 2176, 3712], um=9.366)
add('positive_external', 'PHerc0306B prize line (to di auto haireton), Reader V3 map from inkfond_sol', PO + 'inkfond_sol/maps/base_0306B_final.npz', key='prediction', crop=[420, 1300, 480, 4720], um=8.64)
add('external_unannotated', 'PHerc0841 zone without annotated ink (probably contains ink; not a true negative)', PO + 'inkfond_sol/maps/base_0841_w00.npz', key='prediction', crop=[384, 1408, 1408, 2944], um=9.366)
os.makedirs(B + 'private', exist_ok=True); json.dump(dict(seed=358061, prefix='v', items=items), open(B + 'private/neutral_spec_PRIVATE.json', 'w'), indent=1); print(len(items), 'items')
