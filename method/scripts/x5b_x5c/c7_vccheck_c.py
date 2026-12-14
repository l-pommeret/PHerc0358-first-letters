"""c7_vccheck_c.py : slices rendered by the official tool vc_render_tifxyz (VC3D 66cb7c4, remote public volume + the tifxyz X5c alone) against the planes of my stack keep/XK_stack.npy (X5c).
(a) 5 slices, crop x 1400-2060, y 1220-1700 : best-matching plane, correlation, by region (moved by more than 2 voxels ; re-flattened only ; unchanged).
(b) 25 slices on the window of the mark at the left end of row 2 (x 1560-2160, y 1300-1720) -> keep/VC25_stack.npy for the frozen reader.
(c) 5 slices on the crop of the X5b check (x 1300-2640, y 1900-2800): against my planes, and against the slices that the official tool gave on X5b (must be the same images)."""
import numpy as np, tifffile, glob, json, sys, os
sys.dont_write_bytecode = True
st = np.load('keep/XK_stack.npy', mmap_mode='r'); cm = np.load('keep/XK_corrmask.npz'); chg = np.load('keep/XK_changed_vs_X5.npy'); res = {}
def crop(tag, x0, y0, w, h):
    mv = (cm['moved2'] | cm['bay'])[y0:y0 + h, x0:x0 + w]; rf = chg[y0:y0 + h, x0:x0 + w] & ~mv; un = ~chg[y0:y0 + h, x0:x0 + w]; fs = sorted(glob.glob('vcout_%s/*.tif' % tag)); print(len(fs), 'official slices (%s)' % tag)
    for f in fs:
        a = tifffile.imread(f).astype(np.float32); best = None
        for k in range(6, 19):
            b = np.asarray(st[k, y0:y0 + h, x0:x0 + w]).astype(np.float32); m = (b > 1) & (a > 0); c = np.corrcoef(a[m], b[m])[0, 1]
            if best is None or c > best[1]: best = (k, float(c))
        k = best[0]; b = np.asarray(st[k, y0:y0 + h, x0:x0 + w]).astype(np.float32); m = (b > 1) & (a > 0); cc = lambda s: round(float(np.corrcoef(a[m & s], b[m & s])[0, 1]), 4) if (m & s).sum() > 100 else None
        r = dict(my_plane=k, corr_whole_crop=round(best[1], 4), corr_moved=cc(mv), corr_reflattened_only=cc(rf), corr_unchanged=cc(un), mean_abs_diff=round(float(np.abs(a[m] - b[m]).mean()), 2), valid_px_official=int((a > 0).sum()), valid_px_mine=int((b > 1).sum()))
        res[tag + '_' + f.split('/')[-1]] = r; print(tag, f.split('/')[-1], r)
crop('a', 1400, 1220, 660, 480); crop('c', 1300, 1900, 1340, 900)
old = sorted(glob.glob('/dev/shm/pommeret_fable0358_x5b/vcout_a/*.tif')); new = sorted(glob.glob('vcout_c/*.tif'))
if len(old) == len(new) and old:
    same = [float((tifffile.imread(o) == tifffile.imread(n)).mean()) for o, n in zip(old, new)]; res['c_official_slices_of_X5c_equal_those_of_X5b_share_of_pixels'] = [round(s, 5) for s in same]; print('official slices on X5c = official slices on X5b (sign-6 crop), share of identical pixels:', same)
fs = sorted(glob.glob('vcout_b/*.tif')); a = np.stack([tifffile.imread(f) for f in fs]).astype(np.uint8); print('official stack (b)', a.shape); x0, y0 = 1560, 1300; hh, ww = a.shape[1:]
for i in (0, 12, 24):
    c = [np.corrcoef(a[i][a[i] > 0].astype(np.float32), np.asarray(st[k, y0:y0 + hh, x0:x0 + ww])[a[i] > 0].astype(np.float32))[0, 1] for k in range(25)]; print('official slice', i, '-> my plane', int(np.argmax(c)), 'corr %.3f' % max(c)); res['b_slice_%d' % i] = dict(my_plane=int(np.argmax(c)), corr=round(float(max(c)), 4))
np.save('keep/VC25_stack.npy', a); json.dump(res, open('private/vc_render_check_X5c.json', 'w'), indent=1)
