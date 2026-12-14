"""rt.py TAG [--known] [--shift] : ordered RETURN test of the pile follower, cell by cell (300 px), in the slab of stageA (features kept in A_TAG_feat.npz).
For each cell that holds at least 1.5 mm2 of locked faces at more than 200 px from X5b: the follower is started again from the locked faces of the cell
ALONE (X5b removed) inside a disc of 7.5 mm and we measure where it arrives on X5b (depth of X5b in the slab = truth). CT only.
 --known : the same test from cells INSIDE X5b (seed = X5b in the cell, the rest of X5b removed) : pass rate on known ground ;
 --shift : controls: the seed is moved to the measured air face one lamella above / below (7 to 20 voxels) : must NOT arrive on X5b.
Verdict (as fable0358_deroule): PASS = at least 70 % of the arrival nodes within 2 voxels and |median| < 2 ; FAIL = |median| >= 5 or less than 30 % ;
AMBIGUOUS otherwise ; NOARRIVAL = less than 0.3 mm2 of X5b reached.  Output: private/rt_TAG[_known][_shift].jsonl"""
import sys, json; sys.dont_write_bytecode = True
import pile
from pile import *
from multiprocessing import get_context
tag = sys.argv[1]; known = '--known' in sys.argv; shift = '--shift' in sys.argv; level2 = '--level2' in sys.argv; stg = 2; pile.ST = stg; CS = 4; a2 = stg * stg * MM2
A = np.load(f'{T0}/keep/A_{tag}.npz'); F = np.load(f'{T0}/keep/A_{tag}_feat.npz'); hfin = A['hfin']; cls = A['cls']; truth = A['truth']; win = A['win']; half = int(A['half'])
X = F['X'].astype(np.float32); C = F['C']; ty = F['ty']; tx = F['tx']; E = F['E']; valid = F['valid']; H, W = valid.shape
truth_all = truth.copy(); HO = None
if '--holdout' in sys.argv:     # known-ground calibration of the test itself: surface of a hold-out run ; only the seed part of X5b is a target ; the withheld X5b tells whether each cell is right
    i_ = sys.argv.index('--holdout'); HO = sys.argv[i_ + 1]; ho = np.load(f'{T0}/keep/holdout_{HO}.npz'); hfin = ho['hf']; cls = ho['cl']
    yy, xx = np.meshgrid(np.arange(valid.shape[0]) * stg + win[0], np.arange(valid.shape[1]) * stg + win[2], indexing='ij'); truth = np.where(eval(sys.argv[i_ + 2]), truth, np.nan).astype(np.float32)
x5 = np.isfinite(truth); dist = ndi.distance_transform_edt(~x5) * stg; lk = ((cls == 2) | (cls == 3))
yy, xx = np.meshgrid(np.arange(H) * stg + win[0], np.arange(W) * stg + win[2], indexing='ij'); cy = np.floor(yy / 300).astype(int) * 300; cx = np.floor(xx / 300).astype(int) * 300
jobs = []
target = x5.copy()
if level2:      # second level: cells that did not reach X5b are tested against the part already VERIFIED (X5b + locked faces of level 2 of verify.py)
    lev = np.load(f'{T0}/keep/{tag}_ver.npz')['lev'][::stg, ::stg][:H, :W]; target = x5 | ((lev == 2) & lk); truth = np.where(x5, truth, np.where(target, hfin, np.nan)).astype(np.float32)
    done = {}
    for l in open(f'/workdir/pommeret/ink0306/prix_out/fable0358_geom/private/rt_{tag}_shift.jsonl'):
        r = json.loads(l)
        if r['shift'] == 0: done[r['name']] = r
if known:
    src = x5 & valid & (dist == 0)
    for a in np.unique(cy[src]):
        for b in np.unique(cx[src & (cy == a)]):
            m = src & (cy == a) & (cx == b)
            if m.sum() * a2 >= 4.0: jobs.append((int(a), int(b), 0))
    jobs = jobs[::3]
else:
    src = lk & (dist >= 200)
    for a in np.unique(cy[src]):
        for b in np.unique(cx[src & (cy == a)]):
            m = src & (cy == a) & (cx == b)
            if m.sum() * a2 >= 1.5:
                if level2 and not (done.get(f'c{tag}_{int(a)}_{int(b)}', {}).get('verdict') == 'NOARRIVAL' or (done.get(f'c{tag}_{int(a)}_{int(b)}', {}).get('locked_arrival_mm2') or 0) < 0.3): continue
                jobs.append((int(a), int(b), 0))
                if shift: jobs += [(int(a), int(b), -1), (int(a), int(b), 1)]
def one(job):
    a, b, sh = job; m = src & (cy == a) & (cx == b); ys, xs = np.nonzero(m); yc, xc = int(ys.mean()), int(xs.mean()); R = 400
    r0, r1, q0, q1 = max(0, yc - R), min(H, yc + R), max(0, xc - R), min(W, xc + R); r0 -= r0 % CS; q0 -= q0 % CS; sl = (slice(r0, r1), slice(q0, q1))
    yl, xl = np.meshgrid(np.arange(r0, r1), np.arange(q0, q1), indexing='ij'); disc = (yl - yc) ** 2 + (xl - xc) ** 2 <= R * R
    base = np.where(known, truth, hfin)[sl]; seed = np.where(m[sl], base, np.nan).astype(np.float32); Xc = X[sl]; Cc = C[sl]
    if sh:      # nearest measured air face 7..20 voxels above (sh = -1) or below (+1) the seed
        Xa = np.where(Cc == 1, Xc, np.nan); d = (Xa - seed[:, :, None]) * sh; d = np.where((d >= 7) & (d <= 20), d, np.nan); k = np.nanargmin(np.where(np.isfinite(d), d, 1e9), axis=2)
        v = np.take_along_axis(Xa, k[:, :, None], axis=2)[:, :, 0]; ok = np.isfinite(np.take_along_axis(d, k[:, :, None], axis=2)[:, :, 0]); seed = np.where(ok & np.isfinite(seed), v, np.nan).astype(np.float32)
        if np.isfinite(seed).sum() * a2 < 0.5: return dict(name=f'c{tag}_{a}_{b}', shift=sh, verdict='NOSEED')
    c0 = slice(r0 // CS, (r1 + CS - 1) // CS), slice(q0 // CS, (q1 + CS - 1) // CS)
    hf, cl, rn = follow(Xc, Cc, ty[(slice(None),) + c0], tx[(slice(None),) + c0], E[(slice(None),) + c0], valid[sl] & disc, seed, CS=CS, R=2.5, SEP=4.0, STEP=150, rounds=14, refine=0, joints=False, verbose=False)
    tr = truth[sl]; arr = np.isfinite(tr) & (cl >= 2) & ~np.isfinite(seed) & target[sl] & ~m[sl]
    if known: arr &= ~m[sl]
    extra = {}
    if HO is not None:      # what the withheld X5b says of the locked air faces of this cell
        mm = m & (cls == 2) & np.isfinite(truth_all); ee = (hfin - truth_all)[mm]; extra = dict(cell_truth_mm2=float(mm.sum() * a2), cell_truth_frac_within2=float((np.abs(ee) < 2).mean()) if mm.sum() else None, cell_truth_median=float(np.median(ee)) if mm.sum() else None)
    if arr.sum() * a2 < 0.3: return dict(name=f'c{tag}_{a}_{b}', shift=sh, verdict='NOARRIVAL', seed_mm2=float(np.isfinite(seed).sum() * a2), **extra)
    r_first = rn[arr & (rn > 0)].min() if (arr & (rn > 0)).any() else 0; first = arr & (rn <= r_first + 2); e = (hf - tr)[first]; lkf = first & (cl == 2); el = (hf - tr)[lkf]
    frac = float((np.abs(e) < 2).mean()); med = float(np.median(e))
    v = 'PASS' if (frac >= 0.7 and abs(med) < 2) else ('FAIL' if (abs(med) >= 5 or frac < 0.3) else 'AMBIGUOUS')
    return dict(name=f'c{tag}_{a}_{b}', shift=sh, verdict=v, seed_mm2=float(np.isfinite(seed).sum() * a2), arrival_mm2=float(first.sum() * a2), frac_within2=frac, median=med,
                locked_arrival_mm2=float(lkf.sum() * a2), locked_frac_within2=float((np.abs(el) < 2).mean()) if len(el) else None, locked_median=float(np.median(el)) if len(el) else None, round_first=int(r_first), **extra)
if __name__ == '__main__':
    out = f'/workdir/pommeret/ink0306/prix_out/fable0358_geom/private/rt_{tag}' + ('_known' if known else '') + ('_shift' if shift else '') + ('_level2' if level2 else '') + (f'_holdout_{HO}' if HO else '') + '.jsonl'; os.makedirs(os.path.dirname(out), exist_ok=True)
    print(tag, 'cells', len(jobs), flush=True); res = []
    with get_context('fork').Pool(min(int(os.environ.get('NPROC', '10')), max(1, len(jobs)))) as pool:
        for r in pool.imap_unordered(one, jobs, chunksize=1): res.append(r); print(json.dumps(r), flush=True)
    with open(out, 'w') as f:
        for r in sorted(res, key=lambda r: (r['name'], r['shift'])): f.write(json.dumps(r) + '\n')
    for sh in (0, -1, 1):
        rr = [r for r in res if r['shift'] == sh]
        if rr: print('SUMMARY', tag, 'known' if known else 'new', 'shift', sh, {v: sum(r['verdict'] == v for r in rr) for v in ('PASS', 'FAIL', 'AMBIGUOUS', 'NOARRIVAL', 'NOSEED')})
