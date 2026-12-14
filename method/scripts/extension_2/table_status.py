"""table_status.py PREFIX OUT.json : surface by status and exposure of a global canvas, and response of Reader V3 with its controls on each part."""
import sys, os, json; sys.dont_write_bytecode = True
from lib import *
pref, out = sys.argv[1], sys.argv[2]; g = np.load(pref + '_geo.npz'); st = g['status']; ex = g['expo']; V = g['valid']
L = lambda s: np.load(f'{pref}_{s}.npz')['array'].astype(np.float32) if os.path.exists(f'{pref}_{s}.npz') else None
M = {k: L(k) for k in ('cons_rv3tta', 'rv3_o+00_reverse', 'rv3_o+00_forward', 'rv3_o+00_reverse_shuffle')}
names = {1: 'X5b', 2: 'new, locked on a measured face, supported', 5: 'new, small holes filled inside the supported part', 3: 'new, carried by the layering inside the supported part (contact)', 6: 'new, locked on a measured face, not supported', 7: 'new, return test fails', 4: 'new, carried by the layering elsewhere'}
res = {}; air = (ex == 2) | (ex == 3)
for k, nm in names.items():
    for lab, m in (('all', V & (st == k)), ('in the air', V & (st == k) & air), ('under contact', V & (st == k) & ~air)):
        if m.sum() < 100: continue
        d = dict(mm2=round(float(m.sum() * MM2), 1))
        for kk, a in M.items():
            if a is not None: d[kk + '_frac>0.5_%'] = round(100 * float(np.nanmean(a[m] > 0.5)), 2)
        res[f'{nm} | {lab}'] = d
        print('%-78s %7.1f mm2  cons %5s  read %5s  inverted %5s  permuted %5s' % (f'{nm} | {lab}', d['mm2'], d.get('cons_rv3tta_frac>0.5_%'), d.get('rv3_o+00_reverse_frac>0.5_%'), d.get('rv3_o+00_forward_frac>0.5_%'), d.get('rv3_o+00_reverse_shuffle_frac>0.5_%')))
tot = lambda codes, m=None: round(float((V & np.isin(st, codes) & (True if m is None else m)).sum() * MM2), 1)
res['totals_mm2'] = dict(X5b=tot((1,)), supported=tot((2, 3, 5)), supported_measured_face=tot((2, 5)), supported_in_the_air=tot((2, 3, 5), air), supported_measured_in_the_air=tot((2, 5), air), locked_not_supported=tot((6,)), locked_not_supported_in_the_air=tot((6,), air), return_fails=tot((7,)), carried_elsewhere=tot((4,)))
print(json.dumps(res['totals_mm2'])); json.dump(res, open(out, 'w'), indent=1)
