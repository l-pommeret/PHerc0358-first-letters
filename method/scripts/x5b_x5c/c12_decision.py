"""c12_decision.py : the decision table of the corrections, block by block (the 71 blocks of private/deviation_blocks_100.json).  CT only; nothing here uses a reader.
 T1, T2, T3 : private/blocks_three_tests.json (c8_combine.py).   T4 : private/blocks_twosided_100.json (c11_twosided.py).
 Rule A (the rule of the interrupted study) : T1 and T2 and T3, block of at least 0.5 mm2.
 Rule B (added by the resumption)           : T1 and T3 and T4 (the followed face is reached again from two opposite sides, no side contradicts), block of at least 0.25 mm2.
 A candidate of A or B is corrected only if (R) the followed face is found again in the block with the CT threshold 85 and with the tolerance 0.5 (at least half of the block reached, at least 75 % of
 the arrivals within 3 voxels of the reference following), and (C) after correction the mesh lies on a measured interface more often than X5 did (closure test, c9_closure.py: read from the JSON files given).
 -> private/blocks_decision_table.json"""
import json, numpy as np, sys, os
sys.dont_write_bytecode = True
B = json.load(open('private/deviation_blocks_100.json')); T = {r['block']: r for r in json.load(open('private/blocks_three_tests.json'))}; F = {r['block']: r for r in json.load(open('private/blocks_twosided_100.json'))}
D = np.load('keep/DEV_100.npz'); hc = D['hc'].astype(np.float32); lab = D['lab']; alt = {k: np.load('keep/%s.npz' % f)['hc'].astype(np.float32) for k, f in (('thr100_tol05', 'DEV_100s'), ('thr85_tol07', 'DEV_85'))}
clos = {}
def jl(f):
    t = open(f).read()
    try: return json.loads(t)
    except Exception: return [json.loads(l) for l in t.splitlines() if l.startswith('{')]          # log written line by line
for f in sys.argv[1:] if len(sys.argv) > 1 else ['x5c/private/closure_corrected_blocks.json', 'v3/x5c_with_blocks_41_44/closure_early.log', 'v3/closure_with_block19.json']:
    if os.path.exists(f):
        for r in jl(f): clos.setdefault(tuple(r['bbox_y0_y1_x0_x1']), r)
rows = []
for i, b in enumerate(B):
    sub = lab[b['y0']:b['y1'], b['x0']:b['x1']]; k = int(np.bincount(sub[sub > 0]).argmax()); m = (lab[b['y0']:b['y1'], b['x0']:b['x1']] == k); h = hc[b['y0']:b['y1'], b['x0']:b['x1']]; t = T[i]; f = F[i]
    rep = {}
    for nm, a in alt.items():
        x = a[b['y0']:b['y1'], b['x0']:b['x1']]; r = m & np.isfinite(x) & np.isfinite(h); rep[nm] = dict(reached=round(float(r.sum() / m.sum()), 2), within_3_of_reference=round(float((np.abs(x - h)[r] < 3).mean()), 2) if r.any() else None)
    R = all(v['reached'] >= 0.5 and (v['within_3_of_reference'] or 0) >= 0.75 for v in rep.values())
    A = bool(t['T1_seeds_agree'] and t['T2_ordered_return'] and t['T3_displaced'] and b['mm2'] >= 0.5); Bb = bool(t['T1_seeds_agree'] and t['T3_displaced'] and f['T4_two_opposite_sides'] and b['mm2'] >= 0.25)
    c = None
    for bb, r in clos.items():      # closure of the corrected part whose box overlaps the block most
        oy = min(bb[1], b['y1']) - max(bb[0], b['y0']); ox = min(bb[3], b['x1']) - max(bb[2], b['x0'])
        if oy > 0 and ox > 0 and oy * ox > 0.4 * (b['y1'] - b['y0']) * (b['x1'] - b['x0']): c = dict(corrected_mesh_on_interface=r['X5b']['interface_within_1p5_voxels'], X5_on_interface=r['X5_same_places']['interface_within_1p5_voxels'], corrected_exposed=r['X5b']['exposed_at_least_4_voxels_of_air'], X5_exposed=r['X5_same_places']['exposed_at_least_4_voxels_of_air'])
    Cc = None if c is None else bool(c['corrected_mesh_on_interface'] > c['X5_on_interface'])
    rows.append(dict(block=i, bbox_y0_y1_x0_x1=[b['y0'], b['y1'], b['x0'], b['x1']], mm2=b['mm2'], h_median=b['h_q10_50_90'][1], in_zone=b['in_zone'], touches_signs=b['touches_signs'], T1=bool(t['T1_seeds_agree']), T2=bool(t['T2_ordered_return']), T3=bool(t['T3_displaced']), T3_mesh_right=bool(t['T3_mesh_right']),
                     T4=bool(f['T4_two_opposite_sides']), T4_confirming_sides=f['confirming_sides'], T4_contradicting_sides=f['contradicting_sides'], rule_A=A, rule_B=Bb, reproduction=rep, R_found_again=bool(R), closure=c, C_closure=Cc, corrected=bool((A or Bb) and R and Cc)))
json.dump(rows, open('private/blocks_decision_table.json', 'w'), indent=1)
for r in rows:
    if r['rule_A'] or r['rule_B'] or (r['T1'] and r['T2'] and r['T3']): print(r['block'], r['bbox_y0_y1_x0_x1'], r['mm2'], 'h=%+.1f' % r['h_median'], 'zone' if r['in_zone'] > 0.3 else 'out', 'T1' if r['T1'] else '--', 'T2' if r['T2'] else '--', 'T3' if r['T3'] else '--', 'T4' if r['T4'] else '--', 'contra', r['T4_contradicting_sides'], 'A' if r['rule_A'] else '-', 'B' if r['rule_B'] else '-', 'R' if r['R_found_again'] else 'r', r['reproduction'], 'C', r['C_closure'], r['closure'], '=> CORRECTED' if r['corrected'] else '=> not corrected')
print('corrected:', [r['block'] for r in rows if r['corrected']], '; T1 %d, T2 %d, T3 %d, T4 %d of %d blocks ; T3 says the mesh is right on %d' % (sum(r['T1'] for r in rows), sum(r['T2'] for r in rows), sum(r['T3'] for r in rows), sum(r['T4'] for r in rows), len(rows), sum(r['T3_mesh_right'] for r in rows)))
