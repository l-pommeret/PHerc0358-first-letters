import sys; sys.dont_write_bytecode = True
from pile import *
slab = np.load(f'{T0}/keep/val1_slab.npy'); m = np.load(f'{T0}/keep/val1_meta.npz'); a = m['a']; V = m['V']; half = 48; CS = 4
D, H, W = slab.shape; truth = (half + a)[::ST, ::ST]; Vn = V[::ST, ::ST] & (slab[half] > 0)
t = time.time(); ty, tx, E, Jyy = slopes(slab, sk=float(sys.argv[1]) if len(sys.argv) > 1 else 4.0, sl=float(sys.argv[2]) if len(sys.argv) > 2 else 4.0, CS=CS); print('slopes', ty.shape, '%.0fs' % (time.time() - t), flush=True)
below = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
tc = truth[::CS, ::CS]; Vc = ndi.minimum_filter(Vn.astype(np.uint8), 3)[::CS, ::CS] > 0; Hc, Wc = tc.shape
yy = np.arange(Hc)[:, None] * CS * ST + 400
pin = Vc & (yy > 1900); dom = Vc.copy()
# keep only the part of the domain connected to the pins
lab, n = ndi.label(dom); keep = np.unique(lab[pin]); dom &= np.isin(lab, keep[keep > 0])
h0 = np.where(pin, tc, np.float32(half)); 
# start: nearest pin value
idx = ndi.distance_transform_edt(~pin, return_distances=False, return_indices=True); h0 = np.where(pin, tc, tc[idx[0], idx[1]]).astype(np.float32)
t = time.time(); h, resid = solve(ty, tx, E, h0, pin, dom, CS=CS, below=below, verbose=True); print('solve %.0fs' % (time.time() - t))
err = h - tc; free = dom & ~pin; dist = ndi.distance_transform_edt(~pin) * CS * ST
print('free nodes', free.sum(), ' |err|<2: %.1f%%  <3: %.1f%%  <5: %.1f%% ; median %.2f  p90 |err| %.2f' % (100 * (np.abs(err[free]) < 2).mean(), 100 * (np.abs(err[free]) < 3).mean(), 100 * (np.abs(err[free]) < 5).mean(), np.median(err[free]), np.percentile(np.abs(err[free]), 90)))
for d0, d1 in [(0, 200), (200, 400), (400, 600), (600, 800), (800, 1000), (1000, 1200), (1200, 1500)]:
    s = free & (dist >= d0) & (dist < d1)
    if s.sum() > 20: print('  dist %4d-%4d px : n %6d  median err %+.2f  mean|err| %.2f  <2: %.0f%%  <5: %.0f%%' % (d0, d1, s.sum(), np.median(err[s]), np.abs(err[s]).mean(), 100 * (np.abs(err[s]) < 2).mean(), 100 * (np.abs(err[s]) < 5).mean()))
np.savez(f'{T0}/keep/val1_h.npz', h=h, tc=tc, dom=dom, pin=pin)
import cv2
img = np.full((Hc, Wc, 3), 90, np.uint8); e = np.clip(err, -8, 8) / 8
img[..., 0] = np.where(free, np.clip(255 * (1 - np.maximum(e, 0)), 0, 255), 90); img[..., 2] = np.where(free, np.clip(255 * (1 + np.minimum(e, 0)), 0, 255), 90); img[..., 1] = np.where(free, np.clip(255 * (1 - np.abs(e)), 0, 255), 90); img[pin] = (200, 255, 200)
cv2.imwrite(f'{T0}/keep/val1_err.png', cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
