"""c7_vccheck.py : slices rendered by the official tool vc_render_tifxyz (VC3D 66cb7c4, remote public volume + the tifxyz X5b alone) against the planes of my stack keep/XK_stack.npy.
(a) 5 slices, crop x 1300-2640, y 1900-2800 : best-matching plane, correlation, by region (moved by more than 2 voxels or new ; re-flattened ; unchanged).
(b) 25 slices on the sign-6 window (x 1380-2080, y 1940-2700) -> keep/VC25_stack.npy for the frozen reader."""
import numpy as np, tifffile, glob, json, sys
sys.dont_write_bytecode = True
st = np.load('keep/XK_stack.npy', mmap_mode='r'); cm = np.load('keep/XK_corrmask.npz'); chg = np.load('keep/XK_changed_mask.npy'); res = {}
x0, y0, w, h = 1300, 1900, 1340, 900; mv = (cm['moved2'] | cm['bay'])[y0:y0 + h, x0:x0 + w]; rf = chg[y0:y0 + h, x0:x0 + w] & ~mv; un = ~chg[y0:y0 + h, x0:x0 + w]
fs = sorted(glob.glob('vcout_a/*.tif')); print(len(fs), 'official slices (a)')
for f in fs:
    a = tifffile.imread(f).astype(np.float32); best = None
    for k in range(6, 19):
        b = np.asarray(st[k, y0:y0 + h, x0:x0 + w]).astype(np.float32); m = (b > 1) & (a > 0); c = np.corrcoef(a[m], b[m])[0, 1]
        if best is None or c > best[1]: best = (k, float(c))
    k = best[0]; b = np.asarray(st[k, y0:y0 + h, x0:x0 + w]).astype(np.float32); m = (b > 1) & (a > 0); cc = lambda s: round(float(np.corrcoef(a[m & s], b[m & s])[0, 1]), 4)
    r = dict(my_plane=k, corr_whole_crop=round(best[1], 4), corr_moved_or_new=cc(mv), corr_reflattened_only=cc(rf), corr_unchanged=cc(un), mean_abs_diff=round(float(np.abs(a[m] - b[m]).mean()), 2), valid_px_official=int((a > 0).sum()), valid_px_mine=int((b > 1).sum()),
             valid_px_official_in_bay=int(((a > 0) & cm['bay'][y0:y0 + h, x0:x0 + w]).sum()), bay_px=int(cm['bay'][y0:y0 + h, x0:x0 + w].sum()))
    res[f.split('/')[-1]] = r; print(f.split('/')[-1], r)
fs = sorted(glob.glob('vcout_b/*.tif')); a = np.stack([tifffile.imread(f) for f in fs]).astype(np.uint8); print('official stack (b)', a.shape)
x0, y0 = 1380, 1940; hh, ww = a.shape[1:]
for i in (0, 12, 24):
    c = [np.corrcoef(a[i][a[i] > 0].astype(np.float32), np.asarray(st[k, y0:y0 + hh, x0:x0 + ww])[a[i] > 0].astype(np.float32))[0, 1] for k in range(25)]; print('official slice', i, '-> my plane', int(np.argmax(c)), 'corr %.3f' % max(c)); res['b_slice_%d' % i] = dict(my_plane=int(np.argmax(c)), corr=round(float(max(c)), 4))
np.save('keep/VC25_stack.npy', a); json.dump(res, open('private/vc_render_check_X5b.json', 'w'), indent=1)
