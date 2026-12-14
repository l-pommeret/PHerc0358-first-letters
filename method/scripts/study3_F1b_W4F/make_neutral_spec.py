"""make_neutral_spec.py : writes private/neutral_spec_PRIVATE.json (roles and labels stay private)."""
import json, os, sys
sys.dont_write_bytecode = True
B = '/workdir/pommeret/ink0306/prix_out/fable0358_3/'; M = B + 'maps/'; K = B + 'keep/'; M2 = '/workdir/pommeret/ink0306/prix_out/fable0358_2/maps/'
WIN = [940, 3300, 510, 2442]; items = []
def add(role, label, **kw):
    src = kw.get('source') or (kw.get('mean_of') or kw.get('geomean_of'))[0]
    if not os.path.exists(src): print('MISSING, skipped:', label, src); return
    items.append(dict(role=role, label=label, **kw))
# --- candidates on F1b (hole-filled F1)
add('candidate', 'F1b Reader V3 consensus (o0,-2,+2,r90), mesh holes filled', source=M + 'F1b_cons_rv3tta.npz')
add('candidate', 'F1b Reader V3 o0 reverse, mesh holes filled', source=M + 'F1b_rv3_o+00_reverse.npz')
add('candidate', 'F1b Reader V3 consensus displayed rotated 90 deg CCW', source=M + 'F1b_cons_rv3tta.npz', rot90=1)
add('previous_surface', 'F1 of study 2 (holes not filled), Reader V3 consensus: measures the effect of hole filling', source=M2 + 'F1_cons_rv3tta.npz')
add('candidate_texture', 'F1 local-texture classifier RF 61 px, cross-validated by row bands (weak labels = Reader V3), exposed support only', source=K + 'F1_tex61_cv.npy', mask=K + 'F1_Sd.npy', sigma=4, lo=0.12, hi=0.8)
add('candidate_texture', 'F1 local-texture classifier RF 27 px, cross-validated by row bands, exposed support only', source=K + 'F1_tex27_cv.npy', mask=K + 'F1_Sd.npy', sigma=8, lo=0.12, hi=0.8)
add('candidate_combined', 'F1b geometric mean of Reader V3 consensus and RF61 cross-validated texture map (exposed support only)', source=K + 'F1b_prod_rv3_tex61.npy', lo=0.15, hi=0.8)
add('candidate_handcrafted', 'F1 density of thin off-axis ridges at the interface (no learning, CT only)', source=K + 'F1_rdg.npy', mask=K + 'F1_Sd.npy', sigma=10, lo=0.017, hi=0.125)
add('candidate_ct', 'F1b raw CT one voxel above the interface (4 cm2 window), no model', source=K + 'F1b_ct_p11.npy', kind='ct', lo=50, hi=175, crop=WIN, valid_from=K + 'F1b_geom.npz')
# --- extension: the sheet unrolled through the left fold (bands)
for nm, lab in (('W1T', 'row-2 band'), ('Wr3', 'row-3 band'), ('Wr4', 'row-4 band'), ('Wr1', 'row-1 band'), ('Wm23', 'band between rows 2 and 3'), ('Wm34', 'band between rows 3 and 4'), ('Wm12', 'band between rows 1 and 2'), ('WXX', 'unused')):
    add('candidate_extension', f'{nm}: F1 sheet unrolled through the left fold and up the wall ({lab}), Reader V3 reverse', source=M + f'{nm}_rv3_o+00_reverse.npz')
add('candidate_extension', 'W4F: complete row 2 on one flattened chart (wall, fold, flat part of F1): Reader V3 consensus (o0,-2,+2,r90)', source=M + 'W4F_cons_rv3tta.npz')
add('negative_procedure', 'W4F Reader V3 FORWARD order', source=M + 'W4F_rv3_o+00_forward.npz')
add('candidate_extension', 'W1F: row-2 band of the F1 sheet through the left fold and up the wall, FLATTENED with flatboi (metric chart), Reader V3 reverse', source=M + 'W1F_rv3_o+00_reverse.npz')
add('negative_procedure', 'W1F Reader V3 FORWARD order', source=M + 'W1F_rv3_o+00_forward.npz')
for nm in ('W1T', 'Wr4', 'Wm23'):
    add('negative_procedure', f'{nm} Reader V3 FORWARD order', source=M + f'{nm}_rv3_o+00_forward.npz')
# --- procedure negatives on F1b
add('negative_procedure', 'F1b Reader V3 FORWARD order', source=M + 'F1b_rv3_o+00_forward.npz')
add('negative_procedure', 'F1b Reader V3 reverse, planes SHUFFLED', source=M + 'F1b_rv3_o+00_reverse_shuffle.npz')
add('negative_procedure', 'F1 texture classifier RF 27 px trained with SHIFTED labels (900,700 px), cross-validated, same rendering as the RF27 candidate', source=K + 'F1_tex27_shiftctl_cv.npy', mask=K + 'F1_Sd.npy', sigma=8, lo=0.12, hi=0.8)
add('negative_ct', 'F1b raw CT 8 voxels below the interface (inside the papyrus), same window', source=K + 'F1b_ct_p20.npy', kind='ct', lo=60, hi=200, crop=WIN, valid_from=K + 'F1b_geom.npz')
# --- anatomical negatives, hard controls, positives (maps of study 2 and inkfond_sol, read-only)
add('negative_anatomical', 'opposite wall of the NHM air pocket (nhm/c000) rv3 reverse', source=M2 + 'ctl_nhm_c000_rv3_o+00_reverse.npz')
add('negative_anatomical', 'large exposed face a004t12/c000 rv3 reverse (no response in survey)', source=M2 + 'ctl_a004t12_c000_rv3_o+00_reverse.npz')
add('negative_anatomical', 'large exposed face a003t11/c001 rv3 reverse (no response in survey)', source=M2 + 'ctl_a003t11_c001_rv3_o+00_reverse.npz')
add('negative_transfer_other_chain', 'F1-trained RF27 texture classifier applied to the empty face a003t11/c001, atlas stack of study 1 (other rendering chain: non-specific)', source=K + 'tex27all_a003t11_c001.npy', sigma=8, lo=0.38, hi=0.82)
add('transfer_test_other_chain', 'F1-trained RF27 texture classifier applied to the NHM atlas stack of study 1 (other rendering chain: unspecific blobs)', source=K + 'tex27all_nhm_c001.npy', sigma=8, lo=0.38, hi=0.95)
add('positive_transfer', 'NHM face re-rendered with the F1 chain: F1-trained RF61 texture classifier (mean of the 4 fold models), never trained on this face', source=K + 'NHS_tex61.npy', sigma=6, lo=0.15, hi=0.8)
add('positive_known', 'NHM face re-rendered with the F1 chain, Reader V3 reverse', source=M + 'NHS_rv3_o+00_reverse.npz')
add('negative_procedure', 'NHM face re-rendered with the F1 chain, Reader V3 FORWARD', source=M + 'NHS_rv3_o+00_forward.npz')
add('negative_anatomical_texture', 'opposite wall of the NHM air pocket re-rendered with the F1 chain: F1-trained RF61 texture classifier (less specific than the reader: 8 % of pixels above 0.6)', source=K + 'N0S_tex61.npy', sigma=6, lo=0.15, hi=0.8)
add('negative_anatomical', 'opposite wall of the NHM air pocket re-rendered with the F1 chain, Reader V3 reverse', source=M + 'N0S_rv3_o+00_reverse.npz')
add('hard_control_mass', 'hz2/c037 mass (passes automatic controls, no letter identity) rv3 reverse', source=M2 + 'ctl_hz2_c037_rv3_o+00_reverse.npz')
add('positive_known', 'NHM face (nhm/c001) rv3 reverse', source=M2 + 'ctl_nhm_c001_rv3_o+00_reverse.npz')
add('positive_known', 'NHM face tube reverse', source=M2 + 'ctl_nhm_c001_tube_o+00_reverse.npz')
add('positive_external', 'PHerc0306B prize line (to di auto haireton), Reader V3 map from inkfond_sol', source='/workdir/pommeret/ink0306/prix_out/inkfond_sol/maps/base_0306B_final.npz', key='prediction', crop=[420, 1300, 480, 4720], um=8.64)
add('positive_external', 'PHerc0841 known text, Reader V3 map from inkfond_sol', source='/workdir/pommeret/ink0306/prix_out/inkfond_sol/maps/base_0841_w00.npz', key='prediction', crop=[2176, 3200, 2176, 3712], um=9.366)
add('external_unannotated', 'PHerc0841 zone without annotated ink (probably contains ink; not a true negative)', source='/workdir/pommeret/ink0306/prix_out/inkfond_sol/maps/base_0841_w00.npz', key='prediction', crop=[384, 1408, 1408, 2944], um=9.366)
json.dump(dict(seed=35803, prefix='n', items=items), open(B + 'private/neutral_spec_PRIVATE.json', 'w'), indent=1); print(len(items), 'items')
