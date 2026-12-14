"""rows_table.py PREFIX OUT.json : for every row position (measured rows 1-4, expected rows at the mean pitch elsewhere), what the followed surface offers in the band of the row
(+-1.6 mm around its centre): extent in x, area by status and exposure, reader response and controls on the new part, by 1-mm slices along the row."""
import sys, os, json
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
ROWS = {-2: -950, -1: -300, 0: 350, 1: 1000, 2: 1602, 3: 2275, 4: 2931, 5: 3581, 6: 4231, 7: 4881}; HB = 170
pref, out = sys.argv[1], sys.argv[2]; g = np.load(pref + '_geo.npz'); valid = g['valid']; status = g['status']; expo = g['expo']; Y0, Y1, X0, X1 = [int(t) for t in g['win']]
L = lambda s: np.load(f'{pref}_{s}.npz')['array'].astype(np.float32) if os.path.exists(f'{pref}_{s}.npz') else None
ref = L('cons_rv3tta'); ref = L('rv3_o+00_reverse') if ref is None else ref; inv = L('rv3_o+00_forward'); per = L('rv3_o+00_reverse_shuffle')
res = {}
for r, yc in ROWS.items():
    a, b = yc - HB - Y0, yc + HB - Y0
    if b <= 0 or a >= valid.shape[0]: continue
    a = max(a, 0); v = valid[a:b]; st = status[a:b]; e = expo[a:b]; new = st >= 2; old = st == 1
    if not v.any(): continue
    cols = np.nonzero(v.any(0))[0]; colsn = np.nonzero(new.any(0))[0]
    cov = v.mean(0); xs = np.nonzero(cov >= 0.5)[0]
    d = dict(row=r, centre_y=yc, measured_row=bool(1 <= r <= 4), x_extent_any=[int(cols.min() + X0), int(cols.max() + X0)], x_extent_half_covered=[int(xs.min() + X0), int(xs.max() + X0)] if len(xs) else None,
             old_mm2=round(float(old.sum() * MM2), 1), new_mm2=round(float(new.sum() * MM2), 1), new_open_mm2=round(float((new & (e == 3)).sum() * MM2), 1), new_thin_mm2=round(float((new & (e == 2)).sum() * MM2), 1), new_joint_mm2=round(float((new & (e == 1)).sum() * MM2), 1), new_contact_mm2=round(float((new & (e == 0)).sum() * MM2), 1))
    air = new & (e >= 2) & (e <= 3)
    for nm, M in (('read', ref), ('inverted', inv), ('permuted', per)):
        if M is not None and air.any(): d[nm + '_gt0p5_on_new_air_pct'] = round(float(100 * np.nanmean(M[a:b][air] > 0.5)), 2); d[nm + '_max_on_new_air'] = round(float(np.nanmax(M[a:b][air])), 2)
    sl = []
    for x0 in range((cols.min() // 107) * 107, cols.max() + 1, 107):      # 107 px = 1 mm
        vv = v[:, x0:x0 + 107]; nn = new[:, x0:x0 + 107]; ee = e[:, x0:x0 + 107]
        if not vv.any(): continue
        sl.append(dict(x=int(x0 + X0), covered=round(float(vv.mean()), 2), new=round(float(nn.mean()), 2), air_of_covered=round(float(((ee >= 2) & (ee <= 3) & vv).sum() / max(vv.sum(), 1)), 2), read_max=None if ref is None else round(float(np.nanmax(np.where(vv, ref[a:b, x0:x0 + 107], np.nan))), 2)))
    d['slices_1mm'] = sl; res[str(r)] = d
    print('row %2d : x %s (half covered %s) ; old %.1f new %.1f mm2 (open %.1f thin %.1f joint %.1f contact %.1f) ; new air: read %s inverted %s permuted %s' % (r, d['x_extent_any'], d['x_extent_half_covered'], d['old_mm2'], d['new_mm2'], d['new_open_mm2'], d['new_thin_mm2'], d['new_joint_mm2'], d['new_contact_mm2'], d.get('read_gt0p5_on_new_air_pct'), d.get('inverted_gt0p5_on_new_air_pct'), d.get('permuted_gt0p5_on_new_air_pct')))
json.dump(res, open(out, 'w'), indent=1)
