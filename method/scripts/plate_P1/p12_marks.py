"""p12_marks.py TAG : table of the marks of the Reader V3 consensus on the chart of TAG (components > 0.5 of at least 0.08 mm2, measured with their halo > 0.42),
with every reader, every procedure control, depth stability, cover, position in the fold coordinates, and whether the X3 mesh already had them.
Also: response and exposure along row 3 between the two known signs. Writes /dev/shm/.../TAG_marks.json"""
import sys, json, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
T = sys.argv[1]; D = '/dev/shm/pommeret_fable0358_plaque/'; MM2 = 8.7648e-5; MM = 9.362e-3
L = lambda t: np.load(D + 'maps/%s_%s.npz' % (T, t))['array'].astype(np.float32)
g = np.load(D + '%s_geom.npz' % T); val = g['valid']; sup = g['support']; aux = np.load(D + '%s_aux.npz' % T); gap = aux['gap']; x3 = aux['x3cons']; ch = np.load(D + 'keep/%s_chart.npz' % T); ss = ch['ss']; cc = ch['cc']
c = L('cons_rv3tta'); dep = np.stack([L('rv3_o%+03d_reverse' % o) for o in (-4, -2, 0, 2, 4)]); mn = dep.min(0); np.savez_compressed(D + 'maps/%s_min5_rv3.npz' % T, array=mn.astype(np.float16))
cf = np.nanmean(np.stack([L(t) for t in ['rv3_o+00_forward', 'rv3_o-02_forward', 'rv3_o+02_forward', 'rv3_o+00_forward_r90']]), 0); np.savez_compressed(D + 'maps/%s_cons_rv3tta_FORWARD.npz' % T, array=cf.astype(np.float16))
M = {'tube': L('tube_o+00_reverse'), 'u3d': L('u3d_o+00_reverse'), 'trace': L('trace_o+00_reverse'), 'geo4': L('geo4')}
C = {'fwd4': cf, 'shuffle': L('rv3_o+00_reverse_shuffle'), 'tube_fwd': L('tube_o+00_forward'), 'u3d_fwd': L('u3d_o+00_forward'), 'trace_fwd': L('trace_o+00_forward')}
hole = val & ~np.isfinite(x3); hl, hn = ndi.label(hole); hs_ = ndi.sum(hole, hl, np.arange(1, hn + 1)); hole = hl == (np.argmax(hs_) + 1); np.save(D + '%s_holemask.npy' % T, hole)
print('%s: chart %s, valid %.1f mm2, measured %.0f %%, gap>=3 %.0f %% ; hole of the X3 mesh on this chart: %.2f mm2, measured %.0f %%, measured with gap>=3 %.0f %%' % (T, val.shape, val.sum() * MM2, 100 * sup[val].mean(), 100 * (sup & (gap >= 3))[val].mean(), hole.sum() * MM2, 100 * sup[hole].mean(), 100 * (sup & (gap >= 3))[hole].mean()))
print('share > 0.5 over the chart: ' + ' ; '.join('%s %.2f %%' % (k, 100 * np.nanmean(v[val] > .5)) for k, v in [('consensus', c), ('min5', mn)] + list(M.items()) + list(C.items())))
print('share > 0.5 inside the hole: ' + ' ; '.join('%s %.2f %%' % (k, 100 * np.nanmean(v[hole] > .5)) for k, v in [('consensus', c), ('min5', mn)] + list(M.items()) + list(C.items())))
core, n = ndi.label(np.nan_to_num(c) > 0.5); halo, _ = ndi.label(np.nan_to_num(c) > 0.42); out = []
print('\nid | x0-x1 y0-y1 | fold coords c, s (median) | core>0.5 mm2 | halo>0.42 mm2, w x h mm | peak | cons/min5 | tube/u3d/trace/geo4 (mean in halo ; core px>0.5 share) | controls fwd4/shuffle/tube/u3d/trace (mean ; max) | measured % / gap>=3 % / gap median | in hole % | X3 had it % (X3 mean)')
for i in range(1, n + 1):
    k = core == i; a = k.sum() * MM2
    if a < 0.08: continue
    ys, xs = np.nonzero(k); h = halo == halo[ys[0], xs[0]]; hy, hx = np.nonzero(h)
    rec = dict(id=i, x=[int(hx.min()), int(hx.max())], y=[int(hy.min()), int(hy.max())], c=float(np.median(cc[h])), s=float(np.median(ss[h])), core_mm2=float(a), halo_mm2=float(h.sum() * MM2), w_mm=float((hx.max() - hx.min()) * MM), h_mm=float((hy.max() - hy.min()) * MM), peak=float(c[h].max()), cons=float(c[h].mean()), min5=float(mn[h].mean()),
               models={m: [float(v[h].mean()), float((v[k] > .5).mean())] for m, v in M.items()}, controls={m: [float(np.nanmean(v[h])), float(np.nanmax(v[h]))] for m, v in C.items()}, measured=float(sup[h].mean()), gap3=float((sup & (gap >= 3))[h].mean()), gap_med=float(np.nanmedian(gap[h][sup[h]])) if sup[h].any() else None,
               in_hole=float(hole[h].mean()), x3_cov=float(np.isfinite(x3[h]).mean()), x3_mean=float(np.nanmean(x3[h])) if np.isfinite(x3[h]).any() else None, depth_means=[float(d[h].mean()) for d in dep])
    out.append(rec)
    print('%3d | %4d-%4d %4d-%4d | c %5.0f s %5.0f | %.2f | %.2f, %.2f x %.2f | %.2f | %.2f/%.2f | %s | %s | %.0f / %.0f / %s | %3.0f | %3.0f (%s)' % (i, *rec['x'], *rec['y'], rec['c'], rec['s'], a, rec['halo_mm2'], rec['w_mm'], rec['h_mm'], rec['peak'], rec['cons'], rec['min5'],
          ' '.join('%.2f;%.0f%%' % (v[0], 100 * v[1]) for v in rec['models'].values()), ' '.join('%.2f;%.2f' % tuple(v) for v in rec['controls'].values()), 100 * rec['measured'], 100 * rec['gap3'], rec['gap_med'], 100 * rec['in_hole'], 100 * rec['x3_cov'], '%.2f' % rec['x3_mean'] if rec['x3_mean'] is not None else '-'))
json.dump(out, open(D + '%s_marks.json' % T, 'w'), indent=1)
# marks of the controls themselves
for nm, v in C.items():
    lb, m = ndi.label(np.nan_to_num(v) > 0.5); sz = ndi.sum(lb > 0, lb, np.arange(1, m + 1)) * MM2 if m else np.array([]); print('control %-9s: %d spots > 0.5, largest %.2f mm2 ; inside the hole: %d px' % (nm, m, sz.max() if m else 0, int((np.nan_to_num(v)[hole] > .5).sum())))
