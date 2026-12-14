"""guide_f1curves.py OUT.npz off0,off1,step : level curves off=const of the F1 surface over ALL its chart columns, parameterised by
arc length s (s = 0 at chart column XANCH; gaps counted at 1 voxel per column). Output per offset: s (int), P (zyx), flag (2 measured / 1 valid)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
K = '/workdir/pommeret/ink0306/prix_out/fable0358_2/'
g = np.load(K + 'keep/F1_geom.npz'); Q = g['Q']; valid = g['valid']; sup = g['support']
f = np.load('keep/frame0.npz'); o, tr, tc, n = f['o'], f['tr'], f['tc'], f['n']
out = sys.argv[1]; o0, o1, st = map(int, sys.argv[2].split(',')); XANCH = 750; H, W = valid.shape
D = np.tensordot(tc.astype(np.float32), Q - o.astype(np.float32)[:, None, None], axes=1); res = {}
xs = np.arange(W)
for off in range(o0, o1 + 1, st):
    yi = (D < off).sum(0).astype(int); ok = (yi >= 1) & (yi < H)
    y0 = np.clip(yi - 1, 0, H - 1); y1 = np.clip(yi, 0, H - 1); d0 = D[y0, xs]; d1 = D[y1, xs]; fr = np.clip((off - d0) / np.maximum(d1 - d0, 1e-3), 0, 1)
    ok &= valid[y0, xs] & valid[y1, xs] & (np.abs(d1 - d0) < 3) & (d0 <= off) & (d1 >= off)
    if ok.sum() < 30: continue
    P = (Q[:, y0, xs] * (1 - fr) + Q[:, y1, xs] * fr).T; meas = sup[y0, xs] & ok
    idx = np.nonzero(ok)[0]; ds = np.zeros(len(idx)); 
    for i in range(1, len(idx)):
        gap = idx[i] - idx[i - 1]; ds[i] = np.linalg.norm(P[idx[i]] - P[idx[i - 1]]) if gap == 1 else max(gap, np.linalg.norm(P[idx[i]] - P[idx[i - 1]]))
    s = np.cumsum(ds); ia = np.argmin(np.abs(idx - XANCH)); s = s - s[ia] + (idx[ia] - XANCH)
    # resample at unit arc length; bridge gaps <= 250 columns, break at larger ones
    sg = np.arange(int(np.ceil(s[0])), int(np.floor(s[-1])) + 1); Pg = np.stack([np.interp(sg, s, P[idx, k]) for k in range(3)], 1)
    gapw = np.interp(sg, s[1:], np.diff(idx).astype(float), left=1); keep = gapw <= 250; mg = np.interp(sg, s, meas[idx].astype(float)) > 0.5
    res[off] = (sg[keep].astype(np.int32), Pg[keep].astype(np.float32), np.where(mg[keep], 2, 1).astype(np.uint8))
    if off % 160 == 0: print('off', off, 's', sg[keep][0], sg[keep][-1], 'n', int(keep.sum()), flush=True)
np.savez_compressed(out, offs=np.array(sorted(res)), **{'s%+05d' % k: v[0] for k, v in res.items()}, **{'P%+05d' % k: v[1] for k, v in res.items()}, **{'F%+05d' % k: v[2] for k, v in res.items()})
