"""d3c_compare.py : X5c against X5b (and X5), sign by sign.  Run in x5c/.  -> private/X5c_vs_X5b_signs.json
Per sign (marks of X5b: keep/XK_masks.npz of the base directory): area above 0.5 on X5, X5b, X5c for the image map and the strict reading; Dice X5c / X5b; share of the mark whose chart changed with respect to X5b;
maximum absolute difference between the image maps of X5b and X5c more than 200 px away from the changed chart; controls of X5c in the zone."""
import numpy as np, json, sys
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
MM2 = 9.362e-3 ** 2; B0 = '/dev/shm/pommeret_fable0358_x5b/'; L = lambda p: np.nan_to_num(np.load(p)['array'].astype(np.float32), nan=0.0)
A5 = L('/dev/shm/pommeret_fable0358_x5/maps/XJ_cons_rv3tta.npz'); Ab = L(B0 + 'maps/XK_cons_rv3tta.npz'); Ac = L('maps/XK_cons_rv3tta.npz'); Sb = L(B0 + 'maps/XK_min5_rv3.npz'); Sc = L('maps/XK_min5_rv3.npz')
S = json.load(open('private/signdef_X5.json')); chg = np.load('keep/XK_changed_vs_X5b.npy'); Mc = np.load('keep/XK_masks.npz'); out = dict(signs={})
for s in S:
    n = s['n']; y0, y1, x0, x1 = s['box']; a5 = A5[y0:y1, x0:x1] > 0.5; ab = Ab[y0:y1, x0:x1] > 0.5; ac = Ac[y0:y1, x0:x1] > 0.5
    r = dict(image_mm2=dict(X5=round(float(a5.sum() * MM2), 2), X5b=round(float(ab.sum() * MM2), 2), X5c=round(float(ac.sum() * MM2), 2)), strict_mm2=dict(X5b=round(float((Sb[y0:y1, x0:x1] > 0.5).sum() * MM2), 2), X5c=round(float((Sc[y0:y1, x0:x1] > 0.5).sum() * MM2), 2)),
             dice_X5c_X5b=round(float(2 * (ab & ac).sum() / max(1, ab.sum() + ac.sum())), 4), max_abs_diff_in_box=round(float(np.abs(Ab - Ac)[y0:y1, x0:x1].max()), 3), mark_changed_chart_share=round(float(chg[Mc['hard%d' % n]].mean()), 3))
    out['signs'][str(n)] = r; print('sign %2d image X5 %.2f X5b %.2f X5c %.2f | strict X5b %.2f X5c %.2f | Dice X5c/X5b %.4f | max diff %.3f | chart changed on %.3f of the mark' % (n, r['image_mm2']['X5'], r['image_mm2']['X5b'], r['image_mm2']['X5c'], r['strict_mm2']['X5b'], r['strict_mm2']['X5c'], r['dice_X5c_X5b'], r['max_abs_diff_in_box'], r['mark_changed_chart_share']))
far = ~ndi.binary_dilation(chg, iterations=200) & np.isfinite(np.load('maps/XK_cons_rv3tta.npz')['array']); out['far_from_changed_chart'] = dict(mm2=round(float(far.sum() * MM2), 1), max_abs_diff_image_map=round(float(np.abs(Ab - Ac)[far].max()), 4), identical_pixels=round(float((Ab[far] == Ac[far]).mean()), 5)); print(out['far_from_changed_chart'])
zc = Mc['zone'] & np.load('keep/XK_meshchart.npz')['valid']; Mb = np.load(B0 + 'keep/XK_masks.npz'); zb = Mb['zone'] & np.load(B0 + 'keep/XK_meshchart.npz')['valid']
for k, t in (('image', 'cons_rv3tta'), ('reversed', 'rv3_o+00_forward'), ('reversed_mean4', 'cons_rv3tta_FORWARD'), ('permuted', 'rv3_o+00_reverse_shuffle')):
    b = L(B0 + 'maps/XK_%s.npz' % t); c = L('maps/XK_%s.npz' % t); out['zone_' + k] = dict(X5b_share_gt05=round(float((b[zb] > 0.5).mean()), 5), X5c_share_gt05=round(float((c[zc] > 0.5).mean()), 5), X5c_max=round(float(c[zc].max()), 2)); print('zone', k, out['zone_' + k])
json.dump(out, open('private/X5c_vs_X5b_signs.json', 'w'), indent=1)
