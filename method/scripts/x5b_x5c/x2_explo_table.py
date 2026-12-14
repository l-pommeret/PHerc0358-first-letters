"""x2_explo_table.py : EXPLORATION variant (explo/maps/XE_*), block by block: what the reader gives on the followed face in the candidate blocks that are NOT corrected in X5b
(and in the corrected ones, for reference), against the image of X5 at the same pixels; strict reading; controls; two other readers.  -> private/exploration_blocks_table.json"""
import numpy as np, json, sys
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
MM2 = 9.362e-3 ** 2; E = 'explo/maps/XE_'; L = lambda p: np.nan_to_num(np.load(p + '.npz')['array'].astype(np.float32), nan=0.0)
x5 = L('/dev/shm/pommeret_fable0358_x5/maps/XJ_cons_rv3tta'); cons = np.mean([L(E + t) for t in ('rv3_o+00_reverse', 'rv3_o-02_reverse', 'rv3_o+02_reverse', 'rv3_o+00_reverse_r90')], 0); mn = np.min([L(E + 'rv3_o%+03d_reverse' % o) for o in (-4, -2, 0, 2, 4)], 0)
fw = L(E + 'rv3_o+00_forward'); sh = L(E + 'rv3_o+00_reverse_shuffle'); tu = L(E + 'tube_o+00_reverse'); u3 = L(E + 'u3d_o+00_reverse'); tuf = L(E + 'tube_o+00_forward'); u3f = L(E + 'u3d_o+00_forward')
C = np.load('explo/keep/COR.npz'); blab = C['blab']; w = C['w']; cb = json.load(open('explo/private/correction_blocks.json')); T = {r['block']: r for r in json.load(open('private/blocks_three_tests.json'))}; out = []
for n_, c in enumerate(cb):
    m = (blab == n_ + 1) & (w > 0.5); md = ndi.binary_dilation(m, iterations=25); t = T[c['block']]
    lab, nl = ndi.label((cons > 0.5) & md); sz = ndi.sum(np.ones_like(lab), lab, range(1, nl + 1)) * MM2 if nl else np.array([]); marks = []
    for i in np.argsort(-sz)[:3]:
        if sz[i] < 0.08: continue
        k = lab == i + 1; ys, xs = np.nonzero(k); marks.append(dict(mm2=round(float(sz[i]), 2), bbox_y0_y1_x0_x1=[int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())], max=round(float(cons[k].max()), 2), in_X5_image_gt05=round(float((x5[k] > 0.5).mean()), 2), strict_share=round(float((mn[k] > 0.5).mean()), 2),
                                                                         tube384_share=round(float((tu[k] > 0.5).mean()), 2), u3d256_share=round(float((u3[k] > 0.5).mean()), 2), reversed_share=round(float((fw[k] > 0.5).mean()), 3), permuted_share=round(float((sh[k] > 0.5).mean()), 3), reversed_max=round(float(fw[k].max()), 2), share_inside_block=round(float(m[k].mean()), 2)))
    r = dict(block=c['block'], bbox=c['bbox_y0_y1_x0_x1'], moved_mm2=c['moved_mm2'], shift_median=c['shift_q10_50_90_max'][1] * c['sign'], tests=''.join(['1' if t['T1_seeds_agree'] else '-', '2' if t['T2_ordered_return'] else '-', '3' if t['T3_displaced'] else ('x' if t['T3_mesh_right'] else '-')]), in_zone=t['in_zone'],
             in_block_gt05_mm2=dict(X5_image=round(float((x5[m] > 0.5).sum() * MM2), 2), followed_face=round(float((cons[m] > 0.5).sum() * MM2), 2), strict=round(float((mn[m] > 0.5).sum() * MM2), 2), tube384=round(float((tu[m] > 0.5).sum() * MM2), 2), u3d256=round(float((u3[m] > 0.5).sum() * MM2), 2), reversed=round(float((fw[m] > 0.5).sum() * MM2), 2), permuted=round(float((sh[m] > 0.5).sum() * MM2), 2)),
             max_in_block=dict(X5_image=round(float(x5[m].max()), 2), followed_face=round(float(cons[m].max()), 2), reversed=round(float(fw[m].max()), 2), permuted=round(float(sh[m].max()), 2)), marks_touching_block=marks)
    out.append(r); print(json.dumps(r))
json.dump(out, open('private/exploration_blocks_table.json', 'w'), indent=1)
