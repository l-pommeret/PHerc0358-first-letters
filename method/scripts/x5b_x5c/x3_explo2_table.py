"""x3_explo2_table.py : EXPLORATION no. 2 (explo2/maps/XE_*): X5 read on the followed face in ALL 71 blocks, against the image of X5.  Not a surface; reading variant only.
Marks of the followed-face reading (mean of 4 passes above 0.5, at least 0.08 mm2) that touch a changed pixel: share already above 0.5 in the image of X5, strict share, controls, blocks, verdict of the CT tests.
Marks of the image of X5 that touch a changed pixel: share still above 0.5 on the followed face.   -> private/exploration2_all_blocks_marks.json"""
import numpy as np, json, sys
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
MM2 = 9.362e-3 ** 2; E = 'explo2/maps/XE_'; L = lambda p: np.nan_to_num(np.load(p + '.npz')['array'].astype(np.float32), nan=0.0)
x5 = L('/dev/shm/pommeret_fable0358_x5/maps/XJ_cons_rv3tta'); cons = np.mean([L(E + t) for t in ('rv3_o+00_reverse', 'rv3_o-02_reverse', 'rv3_o+02_reverse', 'rv3_o+00_reverse_r90')], 0); mn = np.min([L(E + 'rv3_o%+03d_reverse' % o) for o in (-4, -2, 0, 2, 4)], 0)
fw = L(E + 'rv3_o+00_forward'); sh = L(E + 'rv3_o+00_reverse_shuffle'); ch = np.load('explo2/keep/XE_changed.npy'); C = np.load('explo2/keep/COR_hs.npz'); blab = C['blab']; hs = C['hs']
zone = np.load('/dev/shm/pommeret_fable0358_x5/keep/XJ_masks.npz')['zone']; M = np.load('/dev/shm/pommeret_fable0358_x5/keep/XJ_masks.npz'); dec = {r['block']: r for r in json.load(open('private/blocks_decision_table.json'))}
sign = np.zeros(x5.shape, np.uint8)
for n in range(1, 15): sign[M['soft%d' % n]] = n
chd = ndi.binary_dilation(ch, iterations=10); out = dict(new_or_changed_marks_on_followed_face=[], marks_of_X5_touching_changed_pixels=[])
def verdict(ids): return {int(i): ('corrected' if dec[i]['corrected'] else ('mesh right' if (dec[i]['T3_mesh_right'] or dec[i]['T4_contradicting_sides']) else 'undecided')) + ' ' + ''.join(['1' if dec[i]['T1'] else '-', '2' if dec[i]['T2'] else '-', '3' if dec[i]['T3'] else ('x' if dec[i]['T3_mesh_right'] else '-'), '4' if dec[i]['T4'] else '-']) for i in ids}
lab, n = ndi.label(cons > 0.5)
for i, sl in enumerate(ndi.find_objects(lab)):
    k = lab[sl] == i + 1; a = k.sum() * MM2
    if a < 0.08 or not (k & chd[sl]).any(): continue
    ids = np.unique(blab[sl][k & (blab[sl] > 0)]) - 1; inx5 = float((x5[sl][k] > 0.5).mean()); s = np.unique(sign[sl][k]); s = [int(v) for v in s if v > 0]
    out['new_or_changed_marks_on_followed_face'].append(dict(bbox_y0_y1_x0_x1=[int(sl[0].start), int(sl[0].stop), int(sl[1].start), int(sl[1].stop)], mm2=round(float(a), 2), max=round(float(cons[sl][k].max()), 2), share_on_changed_pixels=round(float(ch[sl][k].mean()), 2), already_in_X5_image=round(inx5, 2),
        strict_share=round(float((mn[sl][k] > 0.5).mean()), 2), reversed_share=round(float((fw[sl][k] > 0.5).mean()), 3), permuted_share=round(float((sh[sl][k] > 0.5).mean()), 3), reversed_max=round(float(fw[sl][k].max()), 2), in_zone=round(float(zone[sl][k].mean()), 2), signs_of_X5=s, shift_median_on_changed=round(float(np.median(hs[sl][k & ch[sl]])), 1) if (k & ch[sl]).any() else None, blocks=verdict(ids)))
lab5, n5 = ndi.label(x5 > 0.5)
for i, sl in enumerate(ndi.find_objects(lab5)):
    k = lab5[sl] == i + 1; a = k.sum() * MM2
    if a < 0.08 or not (k & chd[sl]).any(): continue
    ids = np.unique(blab[sl][k & (blab[sl] > 0)]) - 1; s = np.unique(sign[sl][k]); s = [int(v) for v in s if v > 0]
    out['marks_of_X5_touching_changed_pixels'].append(dict(bbox_y0_y1_x0_x1=[int(sl[0].start), int(sl[0].stop), int(sl[1].start), int(sl[1].stop)], mm2=round(float(a), 2), share_on_changed_pixels=round(float(ch[sl][k].mean()), 2), still_above_0p5_on_followed_face=round(float((cons[sl][k] > 0.5).mean()), 2), in_zone=round(float(zone[sl][k].mean()), 2), signs_of_X5=s, blocks=verdict(ids)))
z = zone & np.isfinite(np.load(E + 'rv3_o+00_reverse.npz')['array']); out['zone'] = dict(X5_image_gt05=round(float((x5[z] > 0.5).mean()), 5), followed_face_gt05=round(float((cons[z] > 0.5).mean()), 5), reversed_gt05=round(float((fw[z] > 0.5).mean()), 5), permuted_gt05=round(float((sh[z] > 0.5).mean()), 5), changed_mm2_in_zone=round(float((ch & zone).sum() * MM2), 1), changed_mm2=round(float(ch.sum() * MM2), 1))
json.dump(out, open('private/exploration2_all_blocks_marks.json', 'w'), indent=1)
print('ZONE', out['zone']); print('--- marks on the followed face that are new or changed (less than 80 % already in the image of X5):')
for m in sorted(out['new_or_changed_marks_on_followed_face'], key=lambda m: -m['mm2']):
    if m['already_in_X5_image'] < 0.8: print(json.dumps(m))
print('--- marks of X5 that lose more than 20 % on the followed face:')
for m in sorted(out['marks_of_X5_touching_changed_pixels'], key=lambda m: -m['mm2']):
    if m['still_above_0p5_on_followed_face'] < 0.8: print(json.dumps(m))
print('--- numbered signs:')
for m in out['marks_of_X5_touching_changed_pixels']:
    if m['signs_of_X5']: print(m['signs_of_X5'], m['mm2'], 'changed share', m['share_on_changed_pixels'], 'still', m['still_above_0p5_on_followed_face'], m['blocks'])
