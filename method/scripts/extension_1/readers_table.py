"""readers_table.py PREFIX OUT.json : part of the pixels above 0.5 for every frozen reader and its inverted-order control, by status and exposure of the global canvas."""
import sys, os, json
sys.dont_write_bytecode = True
import numpy as np
pref, out = sys.argv[1], sys.argv[2]; g = np.load(pref + '_geo.npz'); st = g['status']; e = g['expo']; air = (e == 2) | (e == 3); MM2 = 8.7648e-5; res = {}
parts = {'X5b_air': (st == 1) & air, 'new_verified_air': np.isin(st, [2, 5]) & air, 'new_verified_contact': np.isin(st, [2, 5]) & ~air, 'new_far_unverified_air': (st == 6) & air, 'new_far_failed_air': (st == 7) & air}
for rd in ('rv3', 'tube', 'u3d', 'trace'):
    f = {k: f'{pref}_{rd}_o+00_{k}.npz' for k in ('reverse', 'forward')}
    if not all(os.path.exists(v) for v in f.values()): continue
    a = np.load(f['reverse'])['array'].astype(np.float32); b = np.load(f['forward'])['array'].astype(np.float32); res[rd] = {}
    for nm, m in parts.items():
        mm = m & np.isfinite(a) & np.isfinite(b)
        res[rd][nm] = dict(mm2=round(float(mm.sum() * MM2), 1), read=round(float(100 * (a[mm] > 0.5).mean()), 2), inverted=round(float(100 * (b[mm] > 0.5).mean()), 2))
    print(rd, res[rd])
json.dump(res, open(out, 'w'), indent=1)
