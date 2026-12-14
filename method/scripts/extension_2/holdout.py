"""holdout.py TAG SEEDEXPR NAME : known-ground test of the pile follower in the slab of stageA (same features, same settings).
Seed = X5b where SEEDEXPR (window node coordinates yy, xx in chart px) ; the rest of X5b is withheld and serves as truth. Domain limited to 900 px around the
withheld part. Writes private/holdout_NAME.json."""
import sys, json; sys.dont_write_bytecode = True
import pile
from pile import *
tag, expr, name = sys.argv[1], sys.argv[2], sys.argv[3]; stg = 2; pile.ST = stg; CS = 4; a2 = stg * stg * MM2
A = np.load(f'{T0}/keep/A_{tag}.npz'); F = np.load(f'{T0}/keep/A_{tag}_feat.npz'); truth = A['truth']; win = A['win']
X = F['X'].astype(np.float32); C = F['C']; ty = F['ty']; tx = F['tx']; E = F['E']; valid = F['valid']; H, W = valid.shape
yy, xx = np.meshgrid(np.arange(H) * stg + win[0], np.arange(W) * stg + win[2], indexing='ij'); keep = eval(expr); seed = np.where(keep, truth, np.nan).astype(np.float32)
held = np.isfinite(truth) & ~keep; dom = valid & (ndi.distance_transform_edt(~held) * stg <= 900)
t = time.time(); hf, cl, rn = follow(X, C, ty, tx, E, dom, seed, CS=CS, R=2.5, SEP=4.0, STEP=150, rounds=40, refine=2, joints=True, verbose=False); print('follow %.0fs' % (time.time() - t), flush=True)
ev = held & (cl > 0) & np.isfinite(hf); e = hf - truth; lk = (cl == 2) | (cl == 3); gr = gap_reach(lk, cl == 1); dist = ndi.distance_transform_edt(~np.isfinite(seed)) * stg
xt = nearest_cand(X, C, truth, 1); expo = np.abs(xt - truth) < 1.5
def st(m): return dict(mm2=round(float(m.sum() * a2), 1), within2=round(float((np.abs(e[m]) < 2).mean()), 3), from2to5=round(float(((np.abs(e[m]) >= 2) & (np.abs(e[m]) <= 5)).mean()), 3), above5=round(float((e[m] < -5).mean()), 3), below5=round(float((e[m] > 5).mean()), 3)) if m.sum() else dict(mm2=0)
out = dict(tag=tag, seed=expr, held_mm2=round(float(held.sum() * a2), 1), held_exposed_mm2=round(float((held & expo).sum() * a2), 1), all=st(ev), truth_exposed=st(ev & expo), truth_not_exposed=st(ev & ~expo), locked_air=st(ev & (cl == 2)), locked_joint=st(ev & (cl == 3)), carried=st(ev & (cl == 4)),
           locked_air_by_distance={f'{a}-{b}px': st(ev & (cl == 2) & (dist >= a) & (dist < b)) for a, b in ((0, 200), (200, 400), (400, 800), (800, 1500), (1500, 9999))})
print(json.dumps(out, indent=1)); os.makedirs('/workdir/pommeret/ink0306/prix_out/fable0358_geom/private', exist_ok=True); json.dump(out, open(f'/workdir/pommeret/ink0306/prix_out/fable0358_geom/private/holdout_{name}.json', 'w'), indent=1)
np.savez_compressed(f'{T0}/keep/holdout_{name}.npz', hf=hf, cl=cl, held=held, e=np.where(ev, e, np.nan).astype(np.float16))
