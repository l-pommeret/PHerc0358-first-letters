import json, sys, os
sys.dont_write_bytecode = True
M = '/workdir/pommeret/ink0306/prix_out/fable0358_2/maps/'
sp = json.load(open('/workdir/pommeret/ink0306/prix_out/fable0358_2/private/neutral_spec.json'))
have = {it['label'] for it in sp['items']}
def add(role, label, name, **kw):
    f = M + name + '.npz'
    if label in have or not os.path.exists(f): print('skip', label); return
    sp['items'].append(dict(role=role, label=label, source=f, **kw))
add('candidate', 'F1 A-hn seed0 (0306B winners model) reverse', 'F1_ahn0_o+00_reverse', lo=0.3, hi=0.85)
add('candidate', 'F1 product TRACE x A-hn seed0 (winners recipe, one seed)', 'F1_prod_trace_ahn0', lo=0.06, hi=0.5)
add('negative_procedure', 'F1 A-hn seed0 FORWARD order', 'F1_ahn0_o+00_forward', lo=0.3, hi=0.85)
add('other_site_same_chain', 'CR1: site C peeled surface, fibres straightened (26.75 deg), rv3 reverse', 'CR1_rv3_o+00_reverse')
add('negative_procedure', 'CR1 rv3 FORWARD', 'CR1_rv3_o+00_forward')
add('other_site_same_chain', 'DR1: D field peeled surface, fibres straightened, rv3 reverse (non-specific: forward as strong)', 'DR1_rv3_o+00_reverse')
add('candidate_extension', 'G1: F1 sheet re-charted to the left, re-flattened, rv3 reverse', 'G1_rv3_o+00_reverse')
add('negative_procedure', 'G1 rv3 FORWARD', 'G1_rv3_o+00_forward')
json.dump(sp, open('/workdir/pommeret/ink0306/prix_out/fable0358_2/private/neutral_spec.json', 'w'), indent=1); print(len(sp['items']))
