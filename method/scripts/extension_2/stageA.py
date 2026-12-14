"""stageA.py TAG STATE.npz [SEEDEXPR] : pile-following of F1 from X5b in ONE slab straightened on a smoothed guide surface.
Guide: a previously followed surface (here the exploration state of fable0358_deroule: positions on a chart canvas whose old part is X5b), smoothed
25 px so that it is continuous ; it only defines the frame, the surface itself is decided here on the CT (slopes of the layering + measured faces).
Writes keep/A_TAG.npz : Pg, N (guide, node grid), hfin, cls, rnd, gr, win ; keep/A_TAG_feat.npz : X, C, ty, tx, E (for the return tests)."""
import sys; sys.dont_write_bytecode = True
import pile
from pile import *
tag = sys.argv[1]; s = np.load(sys.argv[2]); P = s['P']; S = s['S']; it = s['it']; sgn = float(s['sgn']); win = s['win']; H, W = S.shape; half = int(os.environ.get('HALF', '56')); stg = 2; CS = 4; pile.ST = stg
SIG = float(os.environ.get('SIG', '25'))
# guide: normalised Gaussian smoothing of the positions over the followed support ; kept within 40 px of the support
w = ndi.gaussian_filter(S.astype(np.float32), SIG); mean = np.nanmean(P[:, S], axis=1)
Pg = np.stack([ndi.gaussian_filter(np.where(S, P[c] - mean[c], 0), SIG) / np.maximum(w, 1e-4) + mean[c] for c in range(3)]).astype(np.float32)
G = (ndi.distance_transform_edt(~S) <= 40) & (w > 0.02)
if os.environ.get('ROI'):
    yy, xx = np.meshgrid(np.arange(win[0], win[1]), np.arange(win[2], win[3]), indexing='ij'); G &= eval(os.environ['ROI'])
nd = (slice(None, None, stg), slice(None, None, stg)); nd3 = (slice(None),) + nd; Pn = Pg[nd3]; Gn = G[nd]; Sn0 = S[nd] & (it[nd] == 0)
f = Gn; Pz = np.where(f, Pn, 0); dy = np.stack([np.gradient(ndi.gaussian_filter(Pz[c], 1.0), axis=0) for c in range(3)]); dx = np.stack([np.gradient(ndi.gaussian_filter(Pz[c], 1.0), axis=1) for c in range(3)])
Pn_s = np.stack([ndi.gaussian_filter(np.where(f, Pn[c] - mean[c], 0), 2.0) / np.maximum(ndi.gaussian_filter(f.astype(np.float32), 2.0), 1e-4) for c in range(3)])
dy = np.stack([np.gradient(Pn_s[c], axis=0) for c in range(3)]); dx = np.stack([np.gradient(Pn_s[c], axis=1) for c in range(3)]); Nn = np.cross(dy, dx, axis=0); Nn /= np.linalg.norm(Nn, axis=0, keepdims=True) + 1e-9; Nn *= sgn
bad = ~ndi.binary_erosion(f, iterations=3)
if bad.any(): idx = ndi.distance_transform_edt(bad | ~f, return_distances=False, return_indices=True); Nn = Nn[:, idx[0], idx[1]]
Nn = Nn.astype(np.float32); del Pg, w, dy, dx, Pz, Pn_s
t = time.time(); slab = render_slab(Pn, Nn, Gn, half, st=1, B=128, quiet=False); print(tag, 'slab', slab.shape, '%.0fs' % (time.time() - t), flush=True)
valid = Gn & (slab[half] > 0)
t = time.time(); ty, tx, E, _ = slopes(slab, sk=4.0, sl=4.0, CS=CS, stg=stg); X, C = candidates_par(slab); print(tag, 'features %.0fs' % (time.time() - t), flush=True)
ctp = ((slab[half + 1].astype(np.uint16) + slab[half + 2]) // 2).astype(np.uint8); del slab
# seed: X5b itself (old chart), depth of X5b in the slab
Pk = s['P'][nd3]; seed = np.where(Sn0 & valid, half + np.sum((Pn - np.where(Sn0, Pk, 0)) * Nn, axis=0), np.nan).astype(np.float32)
truth = seed.copy()
if len(sys.argv) > 3:        # validation: keep only a part of X5b as seed
    yy, xx = np.meshgrid(np.arange(win[0], win[1], stg), np.arange(win[2], win[3], stg), indexing='ij'); seed[~eval(sys.argv[3])] = np.nan
print(tag, 'seed nodes', np.isfinite(seed).sum(), 'guide offset of X5b: median %.2f p1 %.1f p99 %.1f' % tuple(np.nanpercentile(truth - half, [50, 1, 99])), flush=True)
np.savez(f'{T0}/keep/A_{tag}_feat.npz', X=X.astype(np.float16), C=C, ty=ty, tx=tx, E=E, valid=valid, truth=truth, ctp=ctp)
t = time.time(); hfin, cls, rnd = follow(X, C, ty, tx, E, valid, seed, CS=CS, R=2.5, SEP=4.0, STEP=150, rounds=int(os.environ.get('ROUNDS', '60')), refine=2, joints=True, verbose=True); print(tag, 'follow %.0fs' % (time.time() - t), flush=True)
lk = (cls == 2) | (cls == 3); gr = gap_reach(lk, cls == 1)
np.savez(f'{T0}/keep/A_{tag}.npz', Pg=Pn, N=Nn, hfin=hfin, cls=cls, rnd=rnd, gr=gr, win=win, half=half, seed=seed, truth=truth)
a = stg * stg * MM2; print(tag, 'RESULT: seed %.1f mm2 ; locked air %.1f ; locked joint %.1f ; carried %.1f mm2' % ((cls == 1).sum() * a, (cls == 2).sum() * a, (cls == 3).sum() * a, (cls == 4).sum() * a))
for wd in (0, 20, 60, 100, 200, 300, 9999): print('   locked reached through gaps <= %d px : %.1f mm2' % (wd, (lk & (gr <= wd)).sum() * a))
if len(sys.argv) > 3:
    ev = np.isfinite(truth) & ~np.isfinite(seed) & (cls > 0); e = hfin - truth
    st_ = lambda m: '%.1f mm2 : <2 %.1f%% ; 2-5 %.1f%% ; >5 above %.1f%% below %.1f%%' % (m.sum() * a, 100 * (np.abs(e[m]) < 2).mean(), 100 * ((np.abs(e[m]) >= 2) & (np.abs(e[m]) <= 5)).mean(), 100 * (e[m] < -5).mean(), 100 * (e[m] > 5).mean()) if m.sum() else 'none'
    print(tag, 'KNOWN GROUND all', st_(ev)); print('   locked air', st_(ev & (cls == 2))); print('   locked joint', st_(ev & (cls == 3))); print('   carried', st_(ev & (cls == 4)))
    for wd in (0, 20, 60, 100, 200, 9999): print('   locked, gaps <= %d px :' % wd, st_(ev & lk & (gr <= wd)))
print('STAGEA_DONE', tag, flush=True)
