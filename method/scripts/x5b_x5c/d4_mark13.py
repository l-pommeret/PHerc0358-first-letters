"""d4_mark13.py : the unnumbered mark at the left end of row 2 (mark 13) on X5c, against X5 / X5b (identical there).  Run in x5c/.
Window y 1300-1720, x 1560-2160 of the chart.  Parts: `ridge` = pixels of the window whose source pixel (re-flattening) lies on the corrected ridge (block 33, shift of more than 2 voxels),
`rest` = the other pixels.  For the mark (connected parts of the X5c image map above 0.5 inside the search box of sign 13), the ridge part and the rest:
area above 0.5 on X5 (official map), X5b, X5c ; strict reading (minimum from -4 to +4) ; tube384, u3d256, TRACE ; the stack of the official tool read by Reader V3 ;
mean response by depth (-16 .. +16) on X5c and on X5b (same pixels through the source coordinates) ; controls (reversed order at 5 depths, permuted planes at 3 depths, other readers reversed).
-> private/mark13_on_X5c_table.json"""
import numpy as np, json, sys
sys.dont_write_bytecode = True
import scipy.ndimage as ndi
MM2 = 9.362e-3 ** 2; a, b, c, d = 1300, 1720, 1560, 2160; B0 = '/dev/shm/pommeret_fable0358_x5b/'
L = lambda p: np.nan_to_num(np.load(p)['array'].astype(np.float32), nan=0)
g = np.load('keep/X5b_geom.npz'); sx = g['srcx'][a:b, c:d]; sy = g['srcy'][a:b, c:d]; hs = g['hs'][a:b, c:d]; C = np.load('keep/COR_hs.npz'); cb = json.load(open('private/correction_blocks.json')); l33 = [i + 1 for i, k in enumerate(cb) if k['block'] == 33][0]
iy = np.clip(np.round(sy).astype(int), 0, C['blab'].shape[0] - 1); ix = np.clip(np.round(sx).astype(int), 0, C['blab'].shape[1] - 1); ridge = (np.abs(hs) > 2) & (ndi.binary_dilation(C['blab'] == l33, iterations=12)[iy, ix])
offs = list(range(-16, 17, 2)); R = np.stack([L('maps/M13_rv3_o%+03d_reverse.npz' % o) for o in offs]); Rb = np.stack([L('maps/M13b_rv3_o%+03d_reverse.npz' % o) for o in offs])
F = {o: L('maps/M13_rv3_o%+03d_forward.npz' % o) for o in (-8, -4, 0, 4, 8)}; Sh = {o: L('maps/M13_rv3_o%+03d_reverse_shuffle.npz' % o) for o in (-4, 0, 4)}
cons = L('maps/XK_cons_rv3tta.npz')[a:b, c:d]; x5 = L('/dev/shm/pommeret_fable0358_x5/maps/XJ_cons_rv3tta.npz'); x5b = L(B0 + 'maps/XK_cons_rv3tta.npz')
samp = lambda m: ndi.map_coordinates(m, [sy, sx], order=1, mode='nearest')            # a map of the chart of X5 / X5b (identical here) seen at the pixels of X5c
x5s = samp(x5); x5bs = samp(x5b); Rbs = np.stack([ndi.map_coordinates(Rb[i], [sy - a, sx - c], order=1, mode='nearest') for i in range(len(offs))])
tube = L('maps/M13_tube_o+00_reverse.npz'); u3d = L('maps/M13_u3d_o+00_reverse.npz'); tr = L('maps/M13_trace_o+00_reverse.npz'); tubef = L('maps/M13_tube_o+00_forward.npz'); u3df = L('maps/M13_u3d_o+00_forward.npz'); trf = L('maps/M13_trace_o+00_forward.npz')
strict = R[[offs.index(o) for o in (-4, -2, 0, 2, 4)]].min(0); strictb = Rbs[[offs.index(o) for o in (-4, -2, 0, 2, 4)]].min(0)
V = lambda t: L('maps/VC25_%s.npz' % t); vcc = np.mean([V('rv3_o+00_reverse'), V('rv3_o-02_reverse'), V('rv3_o+02_reverse'), V('rv3_o+00_reverse_r90')], 0); vcf = V('rv3_o+00_forward'); vcs = V('rv3_o+00_reverse_shuffle'); vcmin = np.min([V('rv3_o%+03d_reverse' % o) for o in (-4, -2, 0, 2, 4)], 0)
out = {}; mine = R[offs.index(0)]; out['official_stack_vs_mine'] = dict(corr=round(float(np.corrcoef(V('rv3_o+00_reverse').ravel(), mine.ravel())[0, 1]), 4), dice=round(float(2 * ((V('rv3_o+00_reverse') > 0.5) & (mine > 0.5)).sum() / max(1, (V('rv3_o+00_reverse') > 0.5).sum() + (mine > 0.5).sum())), 3)); print(out['official_stack_vs_mine'])
S = [s for s in json.load(open('private/signdef_X5.json')) if s['n'] == 13][0]['box']; box = np.zeros(cons.shape, bool); box[max(0, S[0] - a):S[1] - a, max(0, S[2] - c):S[3] - c] = True
lab, n = ndi.label(cons > 0.5); sl = ndi.find_objects(lab); ids = [i + 1 for i, s in enumerate(sl) if box[s][lab[s] == i + 1].all() and (lab[s] == i + 1).sum() >= 400]; mark = np.isin(lab, ids)
lab5, n5 = ndi.label(x5s > 0.5); sl5 = ndi.find_objects(lab5); ids5 = [i + 1 for i, s in enumerate(sl5) if box[s][lab5[s] == i + 1].all() and (lab5[s] == i + 1).sum() >= 400]; mark5 = np.isin(lab5, ids5)
print('mark on X5c: %d parts, %.2f mm2 ; on X5 (seen at the same pixels): %d parts, %.2f mm2 ; Dice %.3f' % (len(ids), mark.sum() * MM2, len(ids5), mark5.sum() * MM2, 2 * (mark & mark5).sum() / max(1, mark.sum() + mark5.sum())))
for nm, m in (('whole_window_box', box), ('ridge', ridge & box), ('rest', ~ridge & box)):
    mk = m & mark; prof = [round(float(R[i][mk].mean()), 2) for i in range(len(offs))] if mk.any() else []; profb = [round(float(Rbs[i][mk].mean()), 2) for i in range(len(offs))] if mk.any() else []
    row = dict(px=int(m.sum()), mark_mm2=round(float(mk.sum() * MM2), 2), area_gt05_mm2=dict(X5=round(float((m & (x5s > 0.5)).sum() * MM2), 2), X5b=round(float((m & (x5bs > 0.5)).sum() * MM2), 2), X5c=round(float((m & (cons > 0.5)).sum() * MM2), 2), X5c_strict_min_m4_p4=round(float((m & (strict > 0.5)).sum() * MM2), 2), X5b_strict_min_m4_p4=round(float((m & (strictb > 0.5)).sum() * MM2), 2),
                   tube384=round(float((m & (tube > 0.5)).sum() * MM2), 2), u3d256=round(float((m & (u3d > 0.5)).sum() * MM2), 2), TRACE=round(float((m & (tr > 0.5)).sum() * MM2), 2), official_stack=round(float((m & (vcc > 0.5)).sum() * MM2), 2), official_stack_strict=round(float((m & (vcmin > 0.5)).sum() * MM2), 2)),
               max=dict(X5=round(float(x5s[m].max()), 2), X5c=round(float(cons[m].max()), 2)), mean_response_in_mark_by_depth_X5c=dict(zip(map(str, offs), prof)), mean_response_same_pixels_by_depth_X5b=dict(zip(map(str, offs), profb)),
               controls_area_gt05_mm2=dict(reversed={str(o): round(float((m & (F[o] > 0.5)).sum() * MM2), 2) for o in F}, permuted={str(o): round(float((m & (Sh[o] > 0.5)).sum() * MM2), 2) for o in Sh}, tube384_reversed=round(float((m & (tubef > 0.5)).sum() * MM2), 2), u3d256_reversed=round(float((m & (u3df > 0.5)).sum() * MM2), 2), TRACE_reversed=round(float((m & (trf > 0.5)).sum() * MM2), 2), official_stack_reversed=round(float((m & (vcf > 0.5)).sum() * MM2), 2), official_stack_permuted=round(float((m & (vcs > 0.5)).sum() * MM2), 2)),
               controls_max=dict(reversed=round(float(max(F[o][m].max() for o in F)), 2), permuted=round(float(max(Sh[o][m].max() for o in Sh)), 2)))
    out[nm] = row; print(nm, json.dumps(row))
ys, xs = np.nonzero(mark); out['mark_bbox_chart_y0_y1_x0_x1'] = [int(ys.min() + a), int(ys.max() + a), int(xs.min() + c), int(xs.max() + c)]; ys, xs = np.nonzero(mark5); out['mark_bbox_on_X5_seen_in_X5c_chart'] = [int(ys.min() + a), int(ys.max() + a), int(xs.min() + c), int(xs.max() + c)]
json.dump(out, open('private/mark13_on_X5c_table.json', 'w'), indent=1); np.savez_compressed('keep/M13_parts.npz', ridge=ridge, mark=mark, mark5=mark5, box=box)
