"""stageB.py TAG [box:y0,y1,x0,x1:shift ...] : SECOND PASS of the pile follower in the slab of stageA, anchored on every face that passed an ordered return test.
Anchors (all decided on the CT alone): for each 300-px cell of the first pass,
  - the locked faces of the first pass if their return test passes (level 1: arrival on X5b ; level 2: arrival on the verified part) ;
  - else the measured air face one lamella above or below (7-20 voxels) if ITS return test passes and the other one does not ;
  - boxes given on the command line: the measured air face within 2 voxels of the surface explored by fable0358_deroule in the box, shifted by `shift` lamella
    (0, -1 above, +1 below), when the dedicated ordered return test (rt_custom.py) passes for it.
The follower is then run again from X5b AND the anchors together (two-sided constraints through the contact zones).
Writes keep/A_TAG2.npz (as stageA, plus anc = anchor code per node: 1 cell shift 0, 2 cell level 2, 3 cell shifted face, 4 box)."""
import sys, json; sys.dont_write_bytecode = True
import pile
from pile import *
tag = sys.argv[1]; stg = 2; pile.ST = stg; CS = 4; a2 = stg * stg * MM2
A = np.load(f'{T0}/keep/A_{tag}.npz'); F = np.load(f'{T0}/keep/A_{tag}_feat.npz'); hfin = A['hfin']; cls = A['cls']; truth = A['truth']; win = A['win']; half = int(A['half']); Pg = A['Pg']; N = A['N']
X = F['X'].astype(np.float32); C = F['C']; ty = F['ty']; tx = F['tx']; E = F['E']; valid = F['valid']; H, W = valid.shape
x5 = np.isfinite(truth); dist = ndi.distance_transform_edt(~x5) * stg; lk = (cls == 2) | (cls == 3); src = lk & (dist >= 200)
yy, xx = np.meshgrid(np.arange(H) * stg + win[0], np.arange(W) * stg + win[2], indexing='ij'); cy = np.floor(yy / 300).astype(int) * 300; cx = np.floor(xx / 300).astype(int) * 300
def verdict(r):
    if r is None or r['verdict'] in ('NOARRIVAL', 'NOSEED'): return 'NO'
    a = r.get('locked_arrival_mm2') or 0
    if a < 0.3: return 'NO'
    f = r['locked_frac_within2']; m = r['locked_median']; return 'PASS' if (f >= 0.7 and abs(m) < 2) else ('FAIL' if (abs(m) >= 5 or f < 0.3) else 'AMB')
def shifted(base, sh):
    Xa = np.where(C == 1, X, np.nan); d = (Xa - base[:, :, None]) * sh; d = np.where((d >= 7) & (d <= 20), d, np.nan); k = np.argmin(np.where(np.isfinite(d), d, 1e9), axis=2)
    v = np.take_along_axis(Xa, k[:, :, None], axis=2)[:, :, 0]; ok = np.isfinite(np.take_along_axis(d, k[:, :, None], axis=2)[:, :, 0]); return np.where(ok & np.isfinite(base), v, np.nan).astype(np.float32)
P_ = '/workdir/pommeret/ink0306/prix_out/fable0358_geom/private/'; cells = {}
for l in open(f'{P_}rt_{tag}_shift.jsonl'):
    r = json.loads(l); cells.setdefault(r['name'], {})[r['shift']] = r
L2 = {}
if os.path.exists(f'{P_}rt_{tag}_level2.jsonl'):
    for l in open(f'{P_}rt_{tag}_level2.jsonl'): r = json.loads(l); L2[r['name']] = r
seed = truth.copy(); anc = np.zeros((H, W), np.uint8); log = []
up = None; dn = None
for name, t in cells.items():
    _, a, b = name[1:].split('_'); m = src & (cy == int(a)) & (cx == int(b)); v0, vm, vp = verdict(t.get(0)), verdict(t.get(-1)), verdict(t.get(1)); v2 = verdict(L2.get(name))
    if v0 == 'PASS': seed[m] = hfin[m]; anc[m] = 1; log.append((name, 'first-pass face', round(float(m.sum() * a2), 1)))
    elif v2 == 'PASS': seed[m] = hfin[m]; anc[m] = 2; log.append((name, 'first-pass face (level 2)', round(float(m.sum() * a2), 1)))
    elif (vm == 'PASS') != (vp == 'PASS') and v0 in ('FAIL', 'AMB'):
        sh = -1 if vm == 'PASS' else 1; base = np.where(m, hfin, np.nan).astype(np.float32); s2 = shifted(base, sh); k = np.isfinite(s2); seed[k] = s2[k]; anc[k] = 3; log.append((name, 'face one lamella %s' % ('above' if sh < 0 else 'below'), round(float(k.sum() * a2), 1)))
if len(sys.argv) > 2:
    e = np.load(f'/workdir/pommeret/ink0306/prix_out/fable0358_deroule/surfaces/states/{tag}x_explo.npz'); Pe = e['P'][:, ::stg, ::stg][:, :H, :W]; Se = (e['S'] & (e['it'] > 0))[::stg, ::stg][:H, :W]
    he = half + np.sum((Pg - np.where(Se, Pe, 0)) * N, axis=0); xa = nearest_cand(X, C, he.astype(np.float32), 1)
    for spec in sys.argv[2:]:
        _, bx, sh = spec.split(':'); y0, y1, x0, x1 = [int(v) for v in bx.split(',')]; sh = int(sh); box = Se & valid & (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
        base = np.where(box & (np.abs(xa - he) <= 2.0), xa, np.nan).astype(np.float32); s2 = shifted(base, sh) if sh else base; k = np.isfinite(s2); seed[k] = s2[k]; anc[k] = 4; log.append((spec, 'explored face, shift %d' % sh, round(float(k.sum() * a2), 1)))
for l in log: print('  anchor', l)
print(tag, 'anchors: %.1f mm2 in %d pieces (cells first-pass %.1f, level 2 %.1f, shifted face %.1f, boxes %.1f)' % ((anc > 0).sum() * a2, len(log), (anc == 1).sum() * a2, (anc == 2).sum() * a2, (anc == 3).sum() * a2, (anc == 4).sum() * a2), flush=True)
t = time.time(); hf, cl, rn = follow(X, C, ty, tx, E, valid, seed.astype(np.float32), CS=CS, R=2.5, SEP=4.0, STEP=150, rounds=60, refine=2, joints=True, verbose=False); print(tag, 'follow %.0fs' % (time.time() - t), flush=True)
cl[(cl == 1) & (anc > 0)] = 2      # anchors are measured faces of the new part, not X5b
np.savez(f'{T0}/keep/A_{tag}2.npz', Pg=Pg, N=N, hfin=hf, cls=cl, rnd=rn, gr=np.zeros((H, W), np.int16), win=win, half=half, seed=seed, truth=truth, anc=anc)
print(tag, 'RESULT pass 2: X5b %.1f mm2 ; locked air %.1f ; locked joint %.1f ; carried %.1f mm2 ; first pass was: locked air %.1f, joint %.1f' % ((cl == 1).sum() * a2, (cl == 2).sum() * a2, (cl == 3).sum() * a2, (cl == 4).sum() * a2, (cls == 2).sum() * a2, (cls == 3).sum() * a2))
d = hf - hfin; both = np.isfinite(d) & (cl >= 2) & (cls >= 2); lkb = both & (cl == 2) & (cls == 2)
print(tag, 'pass 2 versus pass 1 where both exist: same face (<2 voxels) %.0f%% of %.1f mm2 ; where both are locked on an air face: %.0f%% of %.1f mm2' % (100 * (np.abs(d[both]) < 2).mean(), both.sum() * a2, 100 * (np.abs(d[lkb]) < 2).mean(), lkb.sum() * a2))
print('STAGEB_DONE', tag, flush=True)
