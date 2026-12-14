"""val1c.py : known-ground test of the progressive horizon (slopes + locking on measured faces). Seed: X5b for chart y > 1900 ; truth: X5b."""
import sys; sys.dont_write_bytecode = True
from pile import *
slab = np.load(f'{T0}/keep/val1_slab.npy'); m = np.load(f'{T0}/keep/val1_meta.npz'); a = m['a']; V = m['V']; half = 48; CS = 4
D, H, W = slab.shape; truth = (half + a)[::ST, ::ST]; Vn = V[::ST, ::ST] & (slab[half] > 0)
import pickle
if not os.path.exists(f'{T0}/keep/val1_feat.npz'):
    ty, tx, E, Jyy = slopes(slab, CS=CS); X, C = candidates_par(slab); np.savez(f'{T0}/keep/val1_feat.npz', ty=ty, tx=tx, E=E, X=X, C=C)
f = np.load(f'{T0}/keep/val1_feat.npz'); ty, tx, E, X, C = f['ty'], f['tx'], f['E'], f['X'], f['C']
R = float(sys.argv[1]) if len(sys.argv) > 1 else 2.5; STEP = int(sys.argv[2]) if len(sys.argv) > 2 else 150; SEP = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
tc = truth[::CS, ::CS]; Vc = ndi.minimum_filter(Vn.astype(np.uint8), 3)[::CS, ::CS] > 0; Hc, Wc = tc.shape
yyc = np.arange(Hc)[:, None] * CS * ST + 400; yyn = np.arange(H)[:, None] * ST + 400
seedc = Vc & (yyc > 1900); dom = Vc.copy(); lab, n = ndi.label(dom); keep = np.unique(lab[seedc]); dom &= np.isin(lab, keep[keep > 0])
pin = seedc.copy(); hpin = np.where(pin, tc, np.nan).astype(np.float32); xl_all = np.full((H, W), np.nan, np.float32); seedn = Vn & (yyn > 1900)
xl_all[seedn] = truth[seedn]
h = None
for rnd in range(14):
    idx = ndi.distance_transform_edt(~pin, return_distances=False, return_indices=True); dist = ndi.distance_transform_edt(~pin) * CS * ST
    act = dom & (dist <= STEP + 60)                 # solve only a ring beyond the pinned set
    h0 = np.where(pin, hpin, hpin[idx[0], idx[1]]) if h is None else np.where(pin, hpin, np.where(np.isfinite(h), h, hpin[idx[0], idx[1]]))
    hs, _ = solve(ty, tx, E, h0.astype(np.float32), pin, act, CS=CS)
    h = np.where(act, hs, np.nan)
    hN = upsample(np.where(np.isfinite(h), h, h0), (H, W), CS)
    ring = ndi.zoom((act & ~pin & (dist <= STEP)).astype(np.uint8), CS, order=0)[:H, :W] > 0
    xl = lock_faces(X, C, hN, r=R, sep=SEP); xl[~ring | ~Vn] = np.nan
    new = np.isfinite(xl) & ~np.isfinite(xl_all); xl_all[new] = xl[new]
    cp = coarse_pins(xl_all, CS); newpin = np.isfinite(cp) & dom & ~pin
    # ring nodes without a locked face: accept the slope horizon itself as known once the ring has been processed (contact / hidden face), so that the front moves on
    passed = act & ~pin & (dist <= STEP) & ~newpin
    hpin = np.where(newpin, cp, hpin); hpin = np.where(passed, h, hpin); pin = pin | newpin | passed
    e = xl_all - truth; lk = np.isfinite(xl_all) & ~seedn
    print('round %d : pinned coarse %d (new locked %d, passed %d) ; locked nodes %d (%.1f mm2) : |err|<2 %.1f%%  >5 %.1f%%' % (rnd, pin.sum(), newpin.sum(), passed.sum(), lk.sum(), lk.sum() * 4 * MM2, 100 * (np.abs(e[lk]) < 2).mean(), 100 * (np.abs(e[lk]) > 5).mean()), flush=True)
    if (dom & ~pin).sum() < 10: break
hN = upsample(np.where(pin, hpin, half), (H, W), CS); hfin = fill_residual(hN, xl_all); domn = ndi.zoom(dom.astype(np.uint8), CS, order=0)[:H, :W] > 0
ev = domn & Vn & ~seedn; e = hfin - truth
# exposure of the truth: an air face within 1.5 voxels of the truth
xt = nearest_cand(X, C, truth.astype(np.float32), 1); expo = np.abs(xt - truth) < 1.5
print('ALL evaluated %.1f mm2 : |err|<2 %.1f%% ; 2-5 %.1f%% ; >5 above %.1f%% below %.1f%%' % (ev.sum() * 4 * MM2, 100 * (np.abs(e[ev]) < 2).mean(), 100 * ((np.abs(e[ev]) >= 2) & (np.abs(e[ev]) <= 5)).mean(), 100 * (e[ev] < -5).mean(), 100 * (e[ev] > 5).mean()))
for nm, s in (('truth exposed', ev & expo), ('truth not exposed', ev & ~expo), ('locked', ev & np.isfinite(xl_all)), ('not locked', ev & ~np.isfinite(xl_all))):
    print('  %-18s %.1f mm2 : |err|<2 %.1f%% ; >5 %.1f%%' % (nm, s.sum() * 4 * MM2, 100 * (np.abs(e[s]) < 2).mean(), 100 * (np.abs(e[s]) > 5).mean()))
np.savez(f'{T0}/keep/val1c_out.npz', hfin=hfin, truth=truth, ev=ev, xl=xl_all)
import cv2
img = np.full((H, W, 3), 90, np.uint8); ee = np.clip(e, -8, 8) / 8
img[..., 0] = np.where(ev, np.clip(255 * (1 - np.maximum(ee, 0)), 0, 255), 90); img[..., 2] = np.where(ev, np.clip(255 * (1 + np.minimum(ee, 0)), 0, 255), 90); img[..., 1] = np.where(ev, np.clip(255 * (1 - np.abs(ee)), 0, 255), 90); img[seedn] = (200, 255, 200)
img[ev & ~np.isfinite(xl_all)] = (img[ev & ~np.isfinite(xl_all)] * 0.75).astype(np.uint8)
cv2.imwrite(f'{T0}/keep/val1c_err.png', img)
