"""d3_compare.py : X5b against X5, sign by sign and for the whole zone (no sign may be degraded).  -> private/X5b_vs_X5_signs_and_controls.json
 - per sign (search boxes of X5): area above 0.5, maximum, Dice of the marks, for the image map (mean of 4 passes), single pass, minimum over 5 depths, tube384, u3d256, TRACE ;
   controls inside the mark of X5b: reversed order (single, mean of 4), permuted planes: share of the mark above 0.5 and maximum ;
 - zone (polygon of each surface) and interlines: share of pixels above 0.5 for every map and control ;
 - far from the changed chart (more than 200 px): maximum absolute difference between the two image maps."""
import numpy as np, json, sys
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
MM2 = 9.362e-3 ** 2; X5 = '/dev/shm/pommeret_fable0358_x5/maps/XJ_'; XB = 'maps/XK_'
L = lambda p: np.nan_to_num(np.load(p + '.npz')['array'].astype(np.float32), nan=0.0)
maps = dict(image='cons_rv3tta', single='rv3_o+00_reverse', min5='min5_rv3', tube384='tube_o+00_reverse', u3d256='u3d_o+00_reverse', TRACE='trace_o+00_reverse', geo4='geo4', reversed='rv3_o+00_forward', reversed_mean4='cons_rv3tta_FORWARD', permuted='rv3_o+00_reverse_shuffle', tube384_reversed='tube_o+00_forward', u3d256_reversed='u3d_o+00_forward', TRACE_reversed='trace_o+00_forward')
A = {k: L(X5 + v) for k, v in maps.items()}; Bm = {k: L(XB + v) for k, v in maps.items()}
S = json.load(open('private/signdef_X5.json')); M5 = np.load('/dev/shm/pommeret_fable0358_x5/keep/XJ_masks.npz'); Mb = np.load('keep/XK_masks.npz'); chg = np.load('keep/XK_changed_mask.npy'); out = dict(signs={}, zone={}, far={})
for s in S:
    n = s['n']; y0, y1, x0, x1 = s['box']; r = {}
    for k in ('image', 'single', 'min5', 'tube384', 'u3d256', 'TRACE'):
        a = A[k][y0:y1, x0:x1] > 0.5; b = Bm[k][y0:y1, x0:x1] > 0.5; r[k] = dict(X5_mm2=round(float(a.sum() * MM2), 2), X5b_mm2=round(float(b.sum() * MM2), 2), dice=round(float(2 * (a & b).sum() / max(1, a.sum() + b.sum())), 3), X5_max=round(float(A[k][y0:y1, x0:x1].max()), 2), X5b_max=round(float(Bm[k][y0:y1, x0:x1].max()), 2))
    mk = Mb['hard%d' % n]; m5 = M5['hard%d' % n]
    r['controls_in_mark_X5b'] = {k: dict(share_gt05=round(float((Bm[k][mk] > 0.5).mean()), 4), max=round(float(Bm[k][mk].max()), 2)) for k in ('reversed', 'reversed_mean4', 'permuted', 'tube384_reversed', 'u3d256_reversed', 'TRACE_reversed')}
    r['controls_in_mark_X5'] = {k: dict(share_gt05=round(float((A[k][m5] > 0.5).mean()), 4), max=round(float(A[k][m5].max()), 2)) for k in ('reversed', 'reversed_mean4', 'permuted')}
    r['mark_changed_chart_share'] = round(float(chg[mk].mean()), 3); out['signs'][str(n)] = r
    print('sign %2d image %.2f -> %.2f mm2 Dice %.3f | min5 %.2f -> %.2f | tube %.2f -> %.2f | u3d %.2f -> %.2f | TRACE %.2f -> %.2f | X5b controls in mark: rev %.3f perm %.3f' % (n, r['image']['X5_mm2'], r['image']['X5b_mm2'], r['image']['dice'], r['min5']['X5_mm2'], r['min5']['X5b_mm2'], r['tube384']['X5_mm2'], r['tube384']['X5b_mm2'], r['u3d256']['X5_mm2'], r['u3d256']['X5b_mm2'], r['TRACE']['X5_mm2'], r['TRACE']['X5b_mm2'], r['controls_in_mark_X5b']['reversed']['share_gt05'], r['controls_in_mark_X5b']['permuted']['share_gt05']))
z5 = M5['zone'] & np.load('/dev/shm/pommeret_fable0358_x5/keep/XJ_meshchart.npz')['valid']; zb = Mb['zone'] & np.load('keep/XK_meshchart.npz')['valid']
def interl(z, Mm):
    rows = {}
    for s in S:
        if s['n'] <= 12: ys = np.nonzero(Mm['hard%d' % s['n']].any(1))[0]; rows.setdefault(s['row'], []).extend([ys.min(), ys.max()])
    m = np.zeros(z.shape, bool); r = sorted(rows)
    for a_, b_ in zip(r[:-1], r[1:]): m[max(rows[a_]) + 60:min(rows[b_]) - 60] = True
    return m & z
i5 = interl(z5, M5); ib = interl(zb, Mb)
for k in maps:
    out['zone'][k] = dict(X5_share_gt05=round(float((A[k][z5] > 0.5).mean()), 5), X5b_share_gt05=round(float((Bm[k][zb] > 0.5).mean()), 5), X5_interlines=round(float((A[k][i5] > 0.5).mean()), 5), X5b_interlines=round(float((Bm[k][ib] > 0.5).mean()), 5), X5b_interlines_max=round(float(Bm[k][ib].max()), 2))
    print('zone %-18s > 0.5 : X5 %.3f %% -> X5b %.3f %% | interlines X5 %.3f %% -> X5b %.3f %% (max %.2f)' % (k, 100 * out['zone'][k]['X5_share_gt05'], 100 * out['zone'][k]['X5b_share_gt05'], 100 * out['zone'][k]['X5_interlines'], 100 * out['zone'][k]['X5b_interlines'], out['zone'][k]['X5b_interlines_max']))
far = ~ndi.binary_dilation(chg, iterations=200) & z5; out['far'] = dict(max_abs_diff_image_map=round(float(np.abs(A['image'] - Bm['image'])[far].max()), 4), corr_zone=round(float(np.corrcoef(A['image'][z5 & zb], Bm['image'][z5 & zb])[0, 1]), 4), zone_mm2_X5=round(float(z5.sum() * MM2), 1), zone_mm2_X5b=round(float(zb.sum() * MM2), 1), interlines_mm2=round(float(ib.sum() * MM2), 1))
# control blobs inside the zone of X5b
for k in ('reversed', 'reversed_mean4', 'permuted'):
    lab, n = ndi.label((Bm[k] > 0.5) & zb); sz = ndi.sum(np.ones_like(lab), lab, range(1, n + 1)) * MM2 if n else []; out['zone'][k]['blobs_mm2'] = sorted([round(float(x), 2) for x in sz if x >= 0.02], reverse=True); out['zone'][k]['max'] = round(float(Bm[k][zb].max()), 2)
    lab5, n5 = ndi.label((A[k] > 0.5) & z5); sz5 = ndi.sum(np.ones_like(lab5), lab5, range(1, n5 + 1)) * MM2 if n5 else []; out['zone'][k]['blobs_mm2_X5'] = sorted([round(float(x), 2) for x in sz5 if x >= 0.02], reverse=True)
    print('control', k, 'blobs in the zone (mm2): X5b', out['zone'][k]['blobs_mm2'], '| X5', out['zone'][k]['blobs_mm2_X5'], '| max', out['zone'][k]['max'])
print(out['far']); json.dump(out, open('private/X5b_vs_X5_signs_and_controls.json', 'w'), indent=1)
