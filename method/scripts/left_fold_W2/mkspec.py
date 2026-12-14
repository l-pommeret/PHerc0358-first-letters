"""mkspec.py NAME [PREV] : private spec of the neutral review set for final surface NAME (maps/NAME_*.npz), with controls reused from study 2."""
import sys, json, os
sys.dont_write_bytecode = True
B = '/workdir/pommeret/ink0306/prix_out/fable0358_gauche/'; M = B + 'maps/'; P2 = '/workdir/pommeret/ink0306/prix_out/fable0358_2/maps/'; PO = '/workdir/pommeret/ink0306/prix_out/'
N = sys.argv[1]; prev = sys.argv[2] if len(sys.argv) > 2 else None; items = []
def add(role, label, src, **kw):
    if not os.path.exists(src): print('MISSING', src); return
    items.append(dict(role=role, label=label, source=src, **kw))
desc = 'F1 sheet re-traced through the left fold (section guide + height-continuous peel), re-flattened (SLIM), rows horizontal'
add('candidate', N + ' rv3 reverse o0 : ' + desc, M + N + '_rv3_o+00_reverse.npz')
add('candidate', N + ' rv3 TTA consensus (o0,-2,+2,r90)', M + N + '_cons_rv3tta.npz')
add('candidate', N + ' tube384 reverse', M + N + '_tube_o+00_reverse.npz')
add('candidate', N + ' u3d256 reverse', M + N + '_u3d_o+00_reverse.npz')
add('candidate', N + ' TRACE reverse', M + N + '_trace_o+00_reverse.npz')
add('candidate', N + ' geometric mean of 4 models', M + N + '_geo4.npz', lo=0.15, hi=0.6)
add('candidate', N + ' rv3 reverse o-4', M + N + '_rv3_o-04_reverse.npz')
add('candidate', N + ' rv3 reverse o0 displayed rotated 90 deg CCW', M + N + '_rv3_o+00_reverse.npz', rot90=1)
if prev:
    add('candidate_intermediate', prev + ' rv3 reverse (same sheet, guide chart + peel only, before 3D growth)', M + prev + '_rv3_o+00_reverse.npz')
    add('candidate_intermediate', prev + ' rv3 TTA consensus', M + prev + '_cons_rv3tta.npz')
    add('negative_procedure', prev + ' rv3 FORWARD order', M + prev + '_rv3_o+00_forward.npz')
    add('negative_procedure', prev + ' rv3 planes SHUFFLED', M + prev + '_rv3_o+00_reverse_shuffle.npz')
add('previous_surface', 'study 2 F1 rv3 reverse o0 (previous best, rows inclined, fold not unrolled)', P2 + 'F1_rv3_o+00_reverse.npz')
add('previous_surface', 'study 2 F1 rv3 TTA consensus', P2 + 'F1_cons_rv3tta.npz')
add('negative_procedure', N + ' rv3 FORWARD order', M + N + '_rv3_o+00_forward.npz')
add('negative_procedure', N + ' rv3 planes SHUFFLED', M + N + '_rv3_o+00_reverse_shuffle.npz')
add('negative_procedure', N + ' tube FORWARD', M + N + '_tube_o+00_forward.npz')
add('negative_procedure', N + ' u3d FORWARD', M + N + '_u3d_o+00_forward.npz')
add('negative_procedure', N + ' TRACE FORWARD', M + N + '_trace_o+00_forward.npz')
add('negative_procedure', 'study 2 F1 rv3 FORWARD', P2 + 'F1_rv3_o+00_forward.npz')
add('negative_procedure', 'NHM face rv3 FORWARD', P2 + 'ctl_nhm_c001_rv3_o+00_forward.npz')
add('negative_anatomical', 'opposite wall of the NHM air pocket (nhm/c000) rv3 reverse', P2 + 'ctl_nhm_c000_rv3_o+00_reverse.npz')
add('negative_anatomical', 'large exposed face a003t11/c001 rv3 reverse (no response in survey)', P2 + 'ctl_a003t11_c001_rv3_o+00_reverse.npz')
add('negative_anatomical', 'large exposed face a004t12/c000 rv3 reverse (no response in survey)', P2 + 'ctl_a004t12_c000_rv3_o+00_reverse.npz')
add('hard_control_mass', 'hz2/c037 mass (passes automatic controls, no letter identity) rv3 reverse', P2 + 'ctl_hz2_c037_rv3_o+00_reverse.npz')
add('hard_control_mass', 'hz2/c037 mass tube reverse', P2 + 'ctl_hz2_c037_tube_o+00_reverse.npz')
add('positive_known', 'NHM face (nhm/c001) rv3 reverse', P2 + 'ctl_nhm_c001_rv3_o+00_reverse.npz')
add('positive_known', 'NHM face tube reverse', P2 + 'ctl_nhm_c001_tube_o+00_reverse.npz')
add('positive_external', 'PHerc0841 known text, Reader V3 map from inkfond_sol', PO + 'inkfond_sol/maps/base_0841_w00.npz', key='prediction', crop=[2176, 3200, 2176, 3712], um=9.366)
add('positive_external', 'PHerc0306B prize line (to di auto haireton), Reader V3 map from inkfond_sol', PO + 'inkfond_sol/maps/base_0306B_final.npz', key='prediction', crop=[420, 1300, 480, 4720], um=8.64)
add('external_unannotated', 'PHerc0841 zone without annotated ink (probably contains ink; not a true negative)', PO + 'inkfond_sol/maps/base_0841_w00.npz', key='prediction', crop=[384, 1408, 1408, 2944], um=9.366)
add('other_site_same_chain', 'CR1: site C peeled surface, fibres straightened, rv3 reverse (study 2)', P2 + 'CR1_rv3_o+00_reverse.npz')
add('candidate_adjacent_lamella', 'lamella just above F1 (U1), study 2, rv3 reverse (a different lamella)', P2 + 'HU1b_rv3_o+00_reverse.npz')
extra = B + 'private/extra_items.json'
if os.path.exists(extra): items += json.load(open(extra))
os.makedirs(B + 'private', exist_ok=True); json.dump(dict(seed=358041, prefix='n', items=items), open(B + 'private/neutral_spec_PRIVATE.json', 'w'), indent=1); print(len(items), 'items')
