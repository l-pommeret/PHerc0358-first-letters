"""rt_custom.py TAG y0,y1,x0,x1 NAME [radius_px=1500] [rounds=18] : ordered return test of a face followed by the EXPLORATION of fable0358_deroule (lamella unknown),
with the pile follower of this study: the seed is the measured air face lying within 2 voxels of the explored surface inside the chart box ; the follower is run
from it alone and we measure where it arrives on X5b (signed distance in voxels, > 0 = deeper than X5b, i.e. the seed face lies on a lamella BELOW the sheet ;
< 0 = above).  Controls: the same from the measured faces one lamella above / below the seed.  CT only.  Output: private/rtc_NAME.json"""
import sys, json; sys.dont_write_bytecode = True
import pile
from pile import *
from multiprocessing import get_context
tag = sys.argv[1]; y0, y1, x0, x1 = [int(v) for v in sys.argv[2].split(',')]; name = sys.argv[3]; RAD = int(sys.argv[4]) if len(sys.argv) > 4 else 1500; ROUNDS = int(sys.argv[5]) if len(sys.argv) > 5 else 18
stg = 2; pile.ST = stg; CS = 4; a2 = stg * stg * MM2
A = np.load(f'{T0}/keep/A_{tag}.npz'); F = np.load(f'{T0}/keep/A_{tag}_feat.npz'); truth = A['truth']; win = A['win']; half = int(A['half']); Pg = A['Pg']; N = A['N']
X = F['X'].astype(np.float32); C = F['C']; ty = F['ty']; tx = F['tx']; E = F['E']; valid = F['valid']; H, W = valid.shape
e = np.load(f'/workdir/pommeret/ink0306/prix_out/fable0358_deroule/surfaces/states/{tag}x_explo.npz'); Pe = e['P'][:, ::stg, ::stg][:, :H, :W]; Se = (e['S'] & (e['it'] > 0))[::stg, ::stg][:H, :W]
he = half + np.sum((Pg - np.where(Se, Pe, 0)) * N, axis=0); yy, xx = np.meshgrid(np.arange(H) * stg + win[0], np.arange(W) * stg + win[2], indexing='ij'); box = Se & valid & (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
xa = nearest_cand(X, C, he.astype(np.float32), 1); base = np.where(box & (np.abs(xa - he) <= 2.0), xa, np.nan).astype(np.float32)
print(name, 'explored face in the box %.2f mm2, of which on a measured air face %.2f mm2' % (box.sum() * a2, np.isfinite(base).sum() * a2), flush=True)
yc, xc = [int(v.mean()) for v in np.nonzero(box)]; R = RAD // stg; r0, r1, q0, q1 = max(0, yc - R), min(H, yc + R), max(0, xc - R), min(W, xc + R); r0 -= r0 % CS; q0 -= q0 % CS; sl = (slice(r0, r1), slice(q0, q1))
yl, xl = np.meshgrid(np.arange(r0, r1), np.arange(q0, q1), indexing='ij'); disc = (yl - yc) ** 2 + (xl - xc) ** 2 <= R * R; c0 = (slice(None), slice(r0 // CS, (r1 + CS - 1) // CS), slice(q0 // CS, (q1 + CS - 1) // CS))
def one(sh):
    seed = base[sl].copy(); Xc = X[sl]; Cc = C[sl]
    if sh:
        Xa = np.where(Cc == 1, Xc, np.nan); d = (Xa - seed[:, :, None]) * sh; d = np.where((d >= 7) & (d <= 20), d, np.nan); k = np.argmin(np.where(np.isfinite(d), d, 1e9), axis=2)
        v = np.take_along_axis(Xa, k[:, :, None], axis=2)[:, :, 0]; ok = np.isfinite(np.take_along_axis(d, k[:, :, None], axis=2)[:, :, 0]); seed = np.where(ok & np.isfinite(seed), v, np.nan).astype(np.float32)
    if np.isfinite(seed).sum() * a2 < 0.3: return dict(shift=sh, verdict='NOSEED')
    hf, cl, rn = follow(Xc, Cc, ty[c0], tx[c0], E[c0], valid[sl] & disc, seed, CS=CS, R=float(os.environ.get('RLOCK', '2.5')), SEP=4.0, STEP=int(os.environ.get('STEP', '150')), rounds=ROUNDS, refine=0, joints=False, verbose=False)
    tr = truth[sl]; arr = np.isfinite(tr) & (cl == 2) & ~np.isfinite(seed); out = dict(shift=sh, seed_mm2=round(float(np.isfinite(seed).sum() * a2), 2), arrival_locked_mm2=round(float(arr.sum() * a2), 2))
    if arr.sum() * a2 < 0.3: out['verdict'] = 'NOARRIVAL'; out['carried_reaches_X5b_mm2'] = round(float((np.isfinite(tr) & (cl == 4)).sum() * a2), 2); return out
    rf = int(rn[arr & (rn > 0)].min()); byr = {}
    for r in range(rf, min(rf + 6, ROUNDS + 1)):
        m = arr & (rn == r)
        if m.sum() > 20: ee = (hf - tr)[m]; byr[r] = dict(mm2=round(float(m.sum() * a2), 2), median=round(float(np.median(ee)), 1), within2=round(float((np.abs(ee) < 2).mean()), 2))
    first = arr & (rn <= rf + 2); ee = (hf - tr)[first]; h, _ = np.histogram(ee, bins=np.arange(-42, 43, 4))
    f = float((np.abs(ee) < 2).mean()); med = float(np.median(ee)); out.update(verdict='PASS' if (f >= 0.7 and abs(med) < 2) else ('FAIL' if (abs(med) >= 5 or f < 0.3) else 'AMBIGUOUS'), first_round=rf, first_arrival_mm2=round(float(first.sum() * a2), 2), median=round(med, 1), within2=round(f, 2), by_round=byr, histogram_4voxel_bins_from_minus42=h.tolist())
    return out
if __name__ == '__main__':
    with get_context('fork').Pool(3) as pool: res = pool.map(one, [0, -1, 1])
    out = dict(name=name, window=tag, box_chart_y0_y1_x0_x1=[y0, y1, x0, x1], seed_explored_face_mm2=round(float(box.sum() * a2), 2), results=res)
    for r in res: print(json.dumps(r))
    json.dump(out, open(f'/workdir/pommeret/ink0306/prix_out/fable0358_geom/private/rtc_{name}.json', 'w'), indent=1)
