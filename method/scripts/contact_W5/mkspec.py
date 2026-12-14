"""mkspec.py : private spec of the neutral review set of study fable0358_contact (surface W5, digital peel P5, controls)."""
import sys, json, os
sys.dont_write_bytecode = True
B = '/workdir/pommeret/ink0306/prix_out/fable0358_contact/'; M = B + 'maps/'; PO = '/workdir/pommeret/ink0306/prix_out/'
P2 = PO + 'fable0358_2/maps/'; G = PO + 'fable0358_gauche/maps/'; F3 = PO + 'fable0358_3/maps/'
items = []
def add(role, label, src, **kw):
    if not os.path.exists(src): print('MISSING', src); return
    items.append(dict(role=role, label=label, source=src, **kw))
W5v = dict(valid_from=B + 'keep/W5_geom.npz')
WIN = [780, 2960, 650, 2740]          # 4 cm2 window (rows, cols) on the W5 canvas
ROWS = {'R1': [660, 1130], 'R2': [1230, 1830], 'R3': [1830, 2440], 'R4': [2500, 3110]}
d5 = 'W5 = W2 (study gauche) + holes/margins filled by lamella-following extension (CT only) + interface re-measured under thin gaps'
# --- candidates on the final surface
add('candidate', 'W5 rv3 TTA consensus (o0,-2,+2,r90), whole zone : ' + d5, M + 'W5_cons_rv3tta.npz', **W5v)
add('candidate', 'W5 rv3 single pass o0', M + 'W5_rv3_o+00_reverse.npz', **W5v)
add('candidate', 'W5 rv3 consensus, 4 cm2 window', M + 'W5_cons_rv3tta.npz', crop=WIN, **W5v)
add('candidate', 'W5 rv3 consensus, 4 cm2 window, steeper tone 0.25-0.60', M + 'W5_cons_rv3tta.npz', crop=WIN, lo=0.25, hi=0.60, **W5v)
add('candidate', 'W5 tube384 reverse', M + 'W5_tube_o+00_reverse.npz', **W5v)
add('candidate', 'W5 u3d256 reverse', M + 'W5_u3d_o+00_reverse.npz', **W5v)
add('candidate', 'W5 TRACE reverse', M + 'W5_trace_o+00_reverse.npz', **W5v)
add('candidate', 'W5 geometric mean of 4 models', M + 'W5_geo4.npz', lo=0.15, hi=0.6, **W5v)
add('candidate', 'W5 rv3 consensus displayed rotated 90 deg CCW', M + 'W5_cons_rv3tta.npz', crop=WIN, rot90=1, **W5v)
for r, (a, b) in ROWS.items():
    add('candidate', f'W5 rv3 consensus, strip of row {r}', M + 'W5_cons_rv3tta.npz', crop=[a, b, 450, 2950], **W5v)
# --- digital peel (virtual removal of the lamella lying on the face)
P5v = dict(valid_from=B + 'keep/P5_geom.npz')
add('candidate_peel', 'P5 rv3 consensus: W5 with the neighbouring lamella digitally removed (smooth cut through the gap minima, contacts cut at interpolated level); whole zone. KNOWN RISK: false strokes on contact bands', M + 'P5_cons_rv3tta.npz', **P5v)
add('candidate_peel', 'P5 rv3 consensus, 4 cm2 window', M + 'P5_cons_rv3tta.npz', crop=WIN, **P5v)
add('candidate_peel', 'P5k rv3 single pass: same peel, contacts left untouched', M + 'P5k_rv3_o+00_reverse.npz', valid_from=B + 'keep/P5k_geom.npz')
add('candidate_peel', 'P1 rv3 single pass: first (ragged) peel on W2', M + 'P1_rv3_o+00_reverse.npz', valid_from=B + 'keep/P1_geom.npz')
for r in ('R2', 'R3'):
    a, b = ROWS[r]; add('candidate_peel', f'P5 rv3 consensus, strip of row {r}', M + 'P5_cons_rv3tta.npz', crop=[a, b, 450, 2950], **P5v)
# --- previous surfaces
add('previous_surface', 'W2 rv3 TTA consensus (study gauche)', G + 'Wv2_cons_rv3tta.npz')
add('previous_surface', 'F1b rv3 TTA consensus (study 3, holes filled)', F3 + 'F1b_cons_rv3tta.npz')
# --- negatives of procedure
add('negative_procedure', 'W5 rv3 FORWARD order', M + 'W5_rv3_o+00_forward.npz', **W5v)
add('negative_procedure', 'W5 rv3 planes SHUFFLED', M + 'W5_rv3_o+00_reverse_shuffle.npz', **W5v)
add('negative_procedure', 'P5 rv3 FORWARD order', M + 'P5_rv3_o+00_forward.npz', **P5v)
add('negative_procedure', 'P5 rv3 planes SHUFFLED', M + 'P5_rv3_o+00_reverse_shuffle.npz', **P5v)
add('negative_procedure', 'P5k rv3 FORWARD order', M + 'P5k_rv3_o+00_forward.npz', valid_from=B + 'keep/P5k_geom.npz')
add('negative_procedure', 'W5 rv3 FORWARD, 4 cm2 window', M + 'W5_rv3_o+00_forward.npz', crop=WIN, **W5v)
add('negative_procedure', 'NHM face rv3 FORWARD', P2 + 'ctl_nhm_c001_rv3_o+00_forward.npz')
# --- negatives specific to the peel: same face, zones without writing
add('negative_peel_blank_zone', 'P5 rv3 consensus, blank zone right of the rows (same face, same peel)', M + 'P5_cons_rv3tta.npz', crop=[500, 3100, 2800, 3793], **P5v)
add('negative_blank_zone', 'W5 rv3 consensus, blank zone right of the rows', M + 'W5_cons_rv3tta.npz', crop=[500, 3100, 2800, 3793], **W5v)
add('negative_peel_blank_zone', 'P5 rv3 consensus, interline R1-R2 strip (same face, same peel)', M + 'P5_cons_rv3tta.npz', crop=[1030, 1320, 572, 2740], **P5v)
# --- underside of the neighbouring lamella (ink transfer hypothesis) and echo
add('negative_anatomical', 'U0 rv3 reverse: UNDERSIDE of the lamella lying above the face (depth flipped): expected empty unless ink was transferred', M + 'U0_rv3_o+00_reverse.npz', valid_from=B + 'keep/U0_geom.npz')
add('echo', 'U0 rv3 forward: same stack read in the order of the written face (echo of W2 letters through the gap)', M + 'U0_rv3_o+00_forward.npz', valid_from=B + 'keep/U0_geom.npz')
# --- synthetic cover control
add('positive_under_synthetic_cover', 'covA_g2: W2 with a foreign lamella pasted 2 voxels above every pixel (letters expected weakened)', M + 'covA_g2_rv3_o+00_reverse.npz')
add('positive_under_synthetic_cover', 'covA_g4: same, 4 voxels above (letters expected nearly intact)', M + 'covA_g4_rv3_o+00_reverse.npz')
# --- texture classifier (cover-blind)
add('physical_control', 'TA: cover-blind local texture classifier (planes 0..+4 of the lamella only, RF 61 px), spatial CV, trained on free pixels', B + 'keep/TA_cv.npz', lo=0.3, hi=0.9, valid_from=B + 'keep/P0_geom.npz')
# --- anatomical negatives, masses, positives (same as previous lots)
add('negative_anatomical', 'opposite wall of the NHM air pocket (nhm/c000) rv3 reverse', P2 + 'ctl_nhm_c000_rv3_o+00_reverse.npz')
add('negative_anatomical', 'large exposed face a003t11/c001 rv3 reverse (no response in survey)', P2 + 'ctl_a003t11_c001_rv3_o+00_reverse.npz')
add('negative_anatomical', 'large exposed face a004t12/c000 rv3 reverse (no response in survey)', P2 + 'ctl_a004t12_c000_rv3_o+00_reverse.npz')
add('hard_control_mass', 'hz2/c037 mass (passes automatic controls, no letter identity) rv3 reverse', P2 + 'ctl_hz2_c037_rv3_o+00_reverse.npz')
add('positive_known', 'NHM face (nhm/c001) rv3 reverse', P2 + 'ctl_nhm_c001_rv3_o+00_reverse.npz')
add('positive_known', 'NHM face tube reverse', P2 + 'ctl_nhm_c001_tube_o+00_reverse.npz')
add('positive_external', 'PHerc0841 known text, Reader V3 map from inkfond_sol', PO + 'inkfond_sol/maps/base_0841_w00.npz', key='prediction', crop=[2176, 3200, 2176, 3712], um=9.366)
add('positive_external', 'PHerc0306B prize line (to di auto haireton), Reader V3 map from inkfond_sol', PO + 'inkfond_sol/maps/base_0306B_final.npz', key='prediction', crop=[420, 1300, 480, 4720], um=8.64)
add('external_unannotated', 'PHerc0841 zone without annotated ink (probably contains ink; not a true negative)', PO + 'inkfond_sol/maps/base_0841_w00.npz', key='prediction', crop=[384, 1408, 1408, 2944], um=9.366)
# --- neighbouring lamella U1 (another wrap), re-rendered with this study's chain and extended to the right of its N
add('candidate_adjacent_lamella', 'U1x rv3 reverse: lamella above the face (U1 of etude0358_3_sol), re-snapped and extended to the right by slope-guided following (a different wrap, not F1)', M + 'U1x_rv3_o+00_reverse.npz', crop=[600, 1900, 1900, 3792], valid_from=B + 'keep/U1x_geom.npz')
add('negative_procedure', 'U1x rv3 FORWARD order', M + 'U1x_rv3_o+00_forward.npz', crop=[600, 1900, 1900, 3792], valid_from=B + 'keep/U1x_geom.npz')
os.makedirs(B + 'private', exist_ok=True); json.dump(dict(seed=358055, prefix='c', items=items), open(B + 'private/neutral_spec_PRIVATE.json', 'w'), indent=1); print(len(items), 'items')
