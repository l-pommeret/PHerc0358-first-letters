"""val3.py : known-ground test of the slope field from the native 3-D structure tensor, with a STRONGLY perturbed guide (tilts up to ~0.5 voxel per px)."""
import sys; sys.dont_write_bytecode = True
import pile
from pile import *
y0, y1, x0, x1 = 400, 2600, 2000, 4400; half = 64; stg = int(sys.argv[1]); CS = 8 // stg; pile.ST = stg
g = np.load(f'{T0}/keep/XK_meshchart.npz'); nd = (slice(y0, y1, stg), slice(x0, x1, stg)); P = g['P'][(slice(None),) + nd].astype(np.float32); N = g['N'][(slice(None),) + nd].astype(np.float32); V = g['valid'][nd]
rng = np.random.default_rng(7); a = ndi.gaussian_filter(rng.standard_normal(V.shape).astype(np.float32), 80 / stg); a *= 15.0 / a.std(); a = np.clip(a, -50, 50)
Pg = P + a[None] * N; truth = half + a
t = time.time(); slab, GS = render_slab(Pg, N, V, half, st=1, B=256 // stg, KS=2); print('render %.0fs' % (time.time() - t), slab.shape, GS.shape, flush=True)
t = time.time(); ty, tx, E = slopes3d(GS, np.where(V, Pg, np.nan), N, half, sk=4.0, sl=8.0 / stg, CS=CS); print('slopes3d %.0fs' % (time.time() - t), ty.shape, flush=True)
t = time.time(); ty2, tx2, E2, _ = slopes(slab, sk=4.0, sl=8.0 / stg, CS=CS, stg=stg); print('slab-space slopes %.0fs' % (time.time() - t), flush=True)
tc = truth[::CS, ::CS]; Vn = V & (slab[half] > 0); Vc = ndi.minimum_filter(Vn.astype(np.uint8), 3)[::CS, ::CS] > 0; Hc, Wc = tc.shape
syt = np.gradient(tc, axis=0) / CS; sxt = np.gradient(tc, axis=1) / CS; m = ndi.binary_erosion(Vc, iterations=3)
print('true slope per px: sd %.3f, p99 %.3f' % (syt[m].std() / stg, np.percentile(np.abs(syt[m]), 99) / stg))
for nm, (a_, b_, e_) in (('native 3-D tensor', (ty, tx, E)), ('slab-space tensor', (ty2, tx2, E2))):
    sym = pile._sample(a_, (tc + 4).astype(np.float32), 2); sxm = pile._sample(b_, (tc + 4).astype(np.float32), 2)
    print(' %s : y corr %.3f reg %.3f rms err %.3f/px | x corr %.3f reg %.3f rms err %.3f/px' % (nm, np.corrcoef(syt[m], sym[m])[0, 1], np.polyfit(syt[m], sym[m], 1)[0], np.sqrt(((sym - syt)[m] ** 2).mean()) / stg, np.corrcoef(sxt[m], sxm[m])[0, 1], np.polyfit(sxt[m], sxm[m], 1)[0], np.sqrt(((sxm - sxt)[m] ** 2).mean()) / stg))
    yyc = np.arange(Hc)[:, None] * CS * stg + y0; pin = Vc & (yyc > 1900); dom = Vc.copy(); lab, n = ndi.label(dom); keep = np.unique(lab[pin]); dom &= np.isin(lab, keep[keep > 0])
    idx = ndi.distance_transform_edt(~pin, return_distances=False, return_indices=True); h0 = np.where(pin, tc, tc[idx[0], idx[1]]).astype(np.float32)
    h, _ = solve(a_, b_, e_, h0, pin, dom, CS=CS, niter=12); err = h - tc; free = dom & ~pin; dist = ndi.distance_transform_edt(~pin) * CS * stg
    for d0, d1 in [(0, 100), (100, 200), (200, 400), (400, 600), (600, 800), (800, 1200)]:
        s = free & (dist >= d0) & (dist < d1)
        if s.sum() > 20: print('     dist %4d-%4d px : median err %+.2f  mean|err| %.2f  <2: %.0f%%  <5: %.0f%%' % (d0, d1, np.median(err[s]), np.abs(err[s]).mean(), 100 * (np.abs(err[s]) < 2).mean(), 100 * (np.abs(err[s]) < 5).mean()))
