"""rt_perturb.py NAME SEED : the return test of the face carrying the signs right of row 1, redone in a slab whose guide is DEFORMED on purpose.
The guide of stageA passes through the explored face (offset 0) and through X5b (offset 0): a horizon that merely stayed parallel to the guide would also
arrive on X5b.  Here the guide is moved along its normals by a smooth random field (sd 8 voxels, +-20, wavelength ~3 mm) before the slab is rendered, so that
a guide-parallel horizon would arrive at a(plate) - a(X5b) != 0 ; a horizon decided by the CT must still arrive at 0.  CT only."""
import sys, json; sys.dont_write_bytecode = True
import pile
from pile import *
from multiprocessing import get_context
name = sys.argv[1]; rs = int(sys.argv[2]); tag = 'R'; stg = 2; pile.ST = stg; CS = 4; a2 = stg * stg * MM2; half = 72
A = np.load(f'{T0}/keep/A_{tag}.npz'); win = A['win']; h0 = int(A['half']); Y0, Y1, X0, X1 = 300, 2100, 4500, 6700
sl = (slice((Y0 - win[0]) // 2, (Y1 - win[0]) // 2), slice((X0 - win[2]) // 2, (X1 - win[2]) // 2)); sl3 = (slice(None),) + sl
Pg = A['Pg'][sl3]; N = A['N'][sl3]; truth0 = A['truth'][sl]; H, W = truth0.shape; rng = np.random.default_rng(rs)
a = ndi.gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), 80); a *= 8.0 / a.std(); a = np.clip(a, -20, 20); Pp = Pg + a[None] * N
F = np.load(f'{T0}/keep/A_{tag}_feat.npz'); valid0 = F['valid'][sl]
slab = render_slab(Pp, N, valid0, half, st=1, B=128); valid = valid0 & (slab[half] > 0)
ty, tx, E, _ = slopes(slab, sk=4.0, sl=4.0, CS=CS, stg=stg); X, C = candidates_par(slab); del slab
truth = truth0 - h0 + half + a          # depth of X5b in the deformed slab
e = np.load(f'/workdir/pommeret/ink0306/prix_out/fable0358_deroule/surfaces/states/{tag}x_explo.npz'); ys = slice(Y0 - win[0], Y1 - win[0], 2); xs = slice(X0 - win[2], X1 - win[2], 2); Pe = e['P'][:, ys, xs]; Se = (e['S'] & (e['it'] > 0))[ys, xs]
he = half + np.sum((Pp - np.where(Se, Pe, 0)) * N, axis=0); yy, xx = np.meshgrid(np.arange(H) * stg + Y0, np.arange(W) * stg + X0, indexing='ij'); box = Se & valid & (yy >= 850) & (yy < 1350) & (xx >= 5650) & (xx < 6450)
xa = nearest_cand(X, C, he.astype(np.float32), 1); base = np.where(box & (np.abs(xa - he) <= 2.0), xa, np.nan).astype(np.float32)
x5 = np.isfinite(truth); ap = float(np.nanmedian(a[box])); ax = float(np.nanmedian(a[x5 & (xx > 4900) & (yy > 800) & (yy < 1700)]))
print(name, 'guide offset: median on the plate %+.1f voxels, on the right lobe of X5b %+.1f : a guide-parallel horizon would arrive at %+.1f' % (ap, ax, ap - ax), flush=True)
def one(sh):
    seed = base.copy()
    if sh:
        Xa = np.where(C == 1, X, np.nan); d = (Xa - seed[:, :, None]) * sh; d = np.where((d >= 7) & (d <= 20), d, np.nan); k = np.argmin(np.where(np.isfinite(d), d, 1e9), axis=2)
        v = np.take_along_axis(Xa, k[:, :, None], axis=2)[:, :, 0]; ok = np.isfinite(np.take_along_axis(d, k[:, :, None], axis=2)[:, :, 0]); seed = np.where(ok & np.isfinite(seed), v, np.nan).astype(np.float32)
    hf, cl, rn = follow(X, C, ty, tx, E, valid, seed, CS=CS, R=2.5, SEP=4.0, STEP=150, rounds=24, refine=0, joints=False, verbose=False)
    arr = x5 & (cl == 2) & ~np.isfinite(seed); out = dict(shift=sh, seed_mm2=round(float(np.isfinite(seed).sum() * a2), 2), arrival_locked_mm2=round(float(arr.sum() * a2), 2))
    if arr.sum() * a2 < 0.3: out['verdict'] = 'NOARRIVAL'; return out
    rf = int(rn[arr & (rn > 0)].min()); first = arr & (rn <= rf + 2); ee = (hf - truth)[first]; f = float((np.abs(ee) < 2).mean()); med = float(np.median(ee))
    out.update(verdict='PASS' if (f >= 0.7 and abs(med) < 2) else ('FAIL' if (abs(med) >= 5 or f < 0.3) else 'AMBIGUOUS'), first_round=rf, first_arrival_mm2=round(float(first.sum() * a2), 2), median=round(med, 1), within2=round(f, 2), guide_parallel_would_arrive_at=round(ap - ax, 1)); return out
if __name__ == '__main__':
    with get_context('fork').Pool(3) as pool: res = pool.map(one, [0, -1, 1])
    for r in res: print(json.dumps(r))
    json.dump(dict(name=name, random_seed=rs, guide_offset_on_plate=ap, guide_offset_on_X5b_right_lobe=ax, results=res), open(f'/workdir/pommeret/ink0306/prix_out/fable0358_geom/private/rtc_{name}.json', 'w'), indent=1)
