import sys; sys.dont_write_bytecode = True
import pile
from pile import *
from grow_deroule import plane_extrap, normals
s = dict(np.load(f'{T0}/keep/V1.npz')); P = s['P']; S = s['S']; sgn = float(s['sgn']); H, W = S.shape; y0, y1, x0, x1 = s['win']; half = 48; stg = int(sys.argv[1]); reach = 200
g = np.load(f'{T0}/keep/XK_meshchart.npz'); P0 = g['P'][:, y0:y1, x0:x1]; V0 = g['valid'][y0:y1, x0:x1]
mean = np.nanmean(P[:, S], axis=1).astype(np.float32); Pc = np.stack([plane_extrap(P[c] - mean[c], S, reach=reach) + mean[c] for c in range(3)])
f = np.isfinite(Pc[0]); new = f & ~S; band = f & (ndi.distance_transform_edt(~new) <= 64); N = normals(Pc, sgn)
nd0 = (slice(None), slice(0, H, stg), slice(0, W, stg)); slab, GS = render_slab(Pc[nd0], N[nd0], band[::stg, ::stg], half, st=1, B=64, KS=2); D, Hs, Ws = slab.shape; pile.ST = stg; CS = max(1, 8 // stg)
ty, tx, E = slopes3d(GS, np.where(band[::stg, ::stg], Pc[nd0], np.nan), N[nd0], half, sk=4.0, sl=8.0 / stg, CS=CS); X, C = candidates_par(slab, tile=128)
nd = (slice(0, H, stg), slice(0, W, stg)); Sn = S[nd]; bn = band[nd] & (slab[half] > 0)
ktrue = half + np.sum((Pc[(slice(None),) + nd] - P0[(slice(None),) + nd]) * N[(slice(None),) + nd], axis=0); Vn = V0[nd]
seed = np.where(Sn & bn, ktrue, np.nan).astype(np.float32)
print('ktrue in ring: min %.1f max %.1f ; |slope| of truth per node: median %.3f p90 %.3f' % (np.nanmin(ktrue[bn & Vn]), np.nanmax(ktrue[bn & Vn]), np.nanmedian(np.abs(np.diff(ktrue, axis=0))[bn[1:] & Vn[1:]]), np.nanpercentile(np.abs(np.diff(ktrue, axis=0))[bn[1:] & Vn[1:]], 90)))
# slope-only horizon in the ring
dom = ndi.minimum_filter(bn.astype(np.uint8), 3)[::CS, ::CS] > 0; cp = coarse_pins(seed, CS); pin = np.isfinite(cp) & dom
idx = ndi.distance_transform_edt(~pin, return_distances=False, return_indices=True); h0 = np.where(pin, cp, cp[idx[0], idx[1]]).astype(np.float32)
hs, _ = solve(ty, tx, E, h0, pin, dom, CS=CS, verbose=True); kc = ktrue[::CS, ::CS]; Vc = Vn[::CS, ::CS]; dist = ndi.distance_transform_edt(~pin) * CS * stg
ev = dom & ~pin & Vc; e = hs - kc
for d0, d1 in ((0, 50), (50, 100), (100, 150), (150, 200)):
    m = ev & (dist > d0) & (dist <= d1); print(' slope horizon, dist %d-%d : n %d median err %+.2f mean|err| %.2f <2 %.0f%%' % (d0, d1, m.sum(), np.median(e[m]), np.abs(e[m]).mean(), 100 * (np.abs(e[m]) < 2).mean()))
# measured slopes vs true slopes along y at the true depth
syt = np.gradient(kc, axis=0) / CS; sxt = np.gradient(kc, axis=1) / CS; sym = pile._sample(ty, (kc + 4).astype(np.float32), 2); sxm = pile._sample(tx, (kc + 4).astype(np.float32), 2)
m = ev & (dist > 20) & (dist < 150); print(' true slope y vs measured: corr %.3f ; regression slope %.3f ; x: corr %.3f reg %.3f' % (np.corrcoef(syt[m], sym[m])[0, 1], np.polyfit(syt[m], sym[m], 1)[0], np.corrcoef(sxt[m], sxm[m])[0, 1], np.polyfit(sxt[m], sxm[m], 1)[0]))
xt = nearest_cand(X, C, ktrue.astype(np.float32), 1); expo = np.abs(xt - ktrue) < 1.5; ring = bn & ~Sn & Vn
print(' truth exposed in ring: %.0f%% ; ring area %.1f mm2' % (100 * expo[ring].mean(), ring.sum() * stg * stg * MM2))
hN = upsample(hs, bn.shape, CS); x = lock_faces(X, C, hN, r=2.5, sep=4.0); lk = np.isfinite(x) & ring
print(' locked %.1f mm2 ; of which within 2 of truth %.1f%%' % (lk.sum() * stg * stg * MM2, 100 * (np.abs(x - ktrue)[lk] < 2).mean()))
for ms in (10, 20, 40):
    for tol in (1.0, 1.5):
        x = lock_faces(X, C, hN, r=2.5, sep=4.0, minsize=ms, tol=tol); lk = np.isfinite(x) & ring; print('   minsize %d tol %.1f : locked %.1f mm2 ; within 2: %.1f%%' % (ms, tol, lk.sum() * stg * stg * MM2, 100 * (np.abs(x - ktrue)[lk] < 2).mean()))
