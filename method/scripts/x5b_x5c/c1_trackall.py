"""c1_trackall.py [TAG] [TOL] : the face-following test of fable0358_signe6 applied to the WHOLE chart of X5.
One seed per numbered sign (the pixel of its mark nearest to the centroid where the CT has an air->papyrus passage within 0.5 voxel of the mesh and at
least 6 voxels of air above), plus the stem of sign 6 used by fable0358_signe6.  From each seed alone, the air->papyrus face is followed over the whole
chart (tracklib.track, tolerance TOL voxel per pixel, CT only).  Writes keep/TR<TAG>_t<TOL>.npz : h_<seed> (float16, depth of the followed face relative
to the X5 mesh, nan = not reached), seeds."""
import sys, os, json, time, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tracklib
TAG = sys.argv[1] if len(sys.argv) > 1 else ''; TOL = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
F = np.load('keep/A%s_faces.npz' % TAG); up = F['up'].astype(np.float32); dn = F['dn']; K, H, W = up.shape
M = np.load('/dev/shm/pommeret_fable0358_x5/keep/XJ_masks.npz')
U0 = np.where(np.isfinite(up), up, 1e9); k0 = np.abs(U0).argmin(0); f0 = np.take_along_axis(U0, k0[None], 0)[0]          # passage nearest to the mesh
D = np.where(np.isfinite(dn), np.asarray(dn, np.float32), -1e9); above = np.where(D < f0[None] - 1e-3, D, -1e9).max(0); gap0 = np.where(above > -1e8, f0 - above, 99.0); del D
seeds = {}
for n in range(1, 13):
    m = M['hard%d' % n]; ok = m & (np.abs(f0) < 0.5) & (gap0 >= 6)
    if n == 8: ok[:, :3700] = False                      # right-hand upright of sign 8 (the established one)
    if n == 6: ok[:] = False; ok[2296:2305, 1766:1775] = (np.abs(f0[2296:2305, 1766:1775]) < 1.0)   # stem of sign 6: the seed of fable0358_signe6 (y 2300, x 1770)
    ys, xs = np.nonzero(ok)
    if len(ys) == 0: print('no seed for sign', n); continue
    my, mx = np.nonzero(m); cy, cx = (my.mean(), mx.mean()) if n != 8 else (my[mx >= 3700].mean(), mx[mx >= 3700].mean())
    if n == 6: cy, cx = 2300, 1770
    j = np.argmin((ys - cy) ** 2 + (xs - cx) ** 2); seeds['s%02d' % n] = (int(ys[j]), int(xs[j]), float(f0[ys[j], xs[j]]))
print('seeds', seeds, flush=True)
out = {}
for name, sd in seeds.items():
    t = time.time(); h, cost = tracklib.track(up, [sd], TOL); ok = np.isfinite(h)
    out['h_' + name] = h.astype(np.float16)
    print(name, 'reached %.1f mm2 ; |h|<1.5: %.3f ; h>3 (face below X5): %.2f mm2 ; h<-3 (above): %.2f mm2 ; %.0fs' % (ok.sum() * 9.362e-3 ** 2, (np.abs(h[ok]) < 1.5).mean(), (h[ok] > 3).sum() * 9.362e-3 ** 2, (h[ok] < -3).sum() * 9.362e-3 ** 2, time.time() - t), flush=True)
np.savez_compressed('keep/TR%s_t%s.npz' % (TAG, ('%.1f' % TOL).replace('.', '')), seeds=json.dumps(seeds), f0=f0.astype(np.float16), gap0=np.clip(gap0, 0, 99).astype(np.float16), **out)
print('TRACKALL_DONE')
