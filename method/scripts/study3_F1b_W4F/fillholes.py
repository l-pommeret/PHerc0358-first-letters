"""fillholes.py GEOM.npz STACK.npy OUT_PREFIX [margin=40] : the flattened mesh of F1 has holes (invalid nodes, multiples of the 12-px mesh step)
that are NOT holes of the papyrus. Interpolate the 3D position field Q and the normal N across them, render the CT there, snap to the
air->papyrus interface when one exists (else keep the interpolated height), and paste the result into a copy of the stack.
A margin of already-valid pixels is re-rendered as a check of the geometry conventions (correlation with the existing stack)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flib import *
from scipy import ndimage as ndi
from ct import load
g = np.load(sys.argv[1]); out = sys.argv[3]; MG = int(sys.argv[4]) if len(sys.argv) > 4 else 40
Q = g['Q'].astype(np.float32); N = g['N'].astype(np.float32); V = g['valid']; S = g['support']; H, W = V.shape
st = np.load(sys.argv[2]); half = 12
holes = ndi.binary_fill_holes(V) & ~V; lab, n = ndi.label(dilate(holes, 3)); print('holes px', int(holes.sum()), 'regions', n, flush=True)
Qf = Q.copy(); Nf = N.copy()
for s_ in (10, 24, 60, 150):
    todo = ~V & ~np.isfinite(np.where(V, 1.0, np.nan)) if False else None
w = {s_: gb(V.astype(np.float32), s_) for s_ in (10, 24, 60)}
for i in range(3):
    q = {s_: gb(np.where(V, Q[i], 0), s_) for s_ in (10, 24, 60)}; nn = {s_: gb(np.where(V, N[i], 0), s_) for s_ in (10, 24, 60)}
    fq = np.where(w[10] > .25, q[10] / np.maximum(w[10], 1e-6), np.where(w[24] > .1, q[24] / np.maximum(w[24], 1e-6), q[60] / np.maximum(w[60], 1e-6)))
    fn = np.where(w[10] > .25, nn[10] / np.maximum(w[10], 1e-6), np.where(w[24] > .1, nn[24] / np.maximum(w[24], 1e-6), nn[60] / np.maximum(w[60], 1e-6)))
    Qf[i] = np.where(V, Q[i], fq); Nf[i] = np.where(V, N[i], fn)
# smooth the patched field lightly inside the holes to avoid steps between scales
hm = dilate(holes, 6)
for i in range(3): Qf[i] = np.where(hm & ~V, gb(Qf[i], 6), Qf[i]); Nf[i] = np.where(hm & ~V, gb(Nf[i], 6), Nf[i])
Nf /= np.maximum(np.linalg.norm(Nf, axis=0), 1e-6)
newst = st.copy(); newV = V.copy(); newS = S.copy(); hsnap = np.zeros((H, W), np.float32); T = 100.0; C = 16
for r, sl in enumerate(ndi.find_objects(lab), 1):
    y0, y1, x0, x1 = max(0, sl[0].start - MG), min(H, sl[0].stop + MG), max(0, sl[1].start - MG), min(W, sl[1].stop + MG)
    pb = Qf[:, y0:y1, x0:x1]; nb = Nf[:, y0:y1, x0:x1]; hole = holes[y0:y1, x0:x1]; vv = V[y0:y1, x0:x1]
    cor = np.stack([pb - (C + 2) * nb, pb + (C + 2) * nb]); lo = np.floor(cor.min((0, 2, 3)) - 3).astype(int); hi = np.ceil(cor.max((0, 2, 3)) + 4).astype(int)
    blk = load(lo, hi, quiet=True)
    thick = np.stack([ndi.map_coordinates(blk, pb - (j - C) * nb - lo[:, None, None], order=1, mode='constant', cval=0, prefilter=False) for j in range(2 * C + 1)]).astype(np.float32)
    # check on the valid margin: thick[C + (k - 12)] should equal st[k]
    mg = vv & ~dilate(hole, 4)
    if mg.sum() > 200:
        cc = np.corrcoef(thick[C][mg], st[12, y0:y1, x0:x1][mg].astype(np.float32))[0, 1]; cc2 = np.corrcoef(thick[C - 2][mg], st[10, y0:y1, x0:x1][mg].astype(np.float32))[0, 1]
    else: cc = cc2 = float('nan')
    G = np.stack([gb(t, 1.5) for t in thick]); best = np.full(hole.shape, np.nan, np.float32); bd = np.full(hole.shape, np.inf, np.float32)
    for k in range(3, 2 * C + 1):
        c = (G[k - 1] < T) & (G[k] >= T) & (G[k - 2] < 92) & (G[k - 3] < 92)
        sub = (k - 1) + np.clip((T - G[k - 1]) / np.maximum(G[k] - G[k - 1], 1e-3), 0, 1) - C; d = np.abs(sub); upd = c & (d < bd); best[upd] = sub[upd]; bd[upd] = d[upd]
    found = np.isfinite(best) & (bd <= 5)
    h = nconv(np.where(found, best, 0), found, 4.0); w4 = gb(found.astype(np.float32), 4.0); h16 = nconv(np.where(found, best, 0), found, 16.0); w16 = gb(found.astype(np.float32), 16.0)
    hs = np.where(w4 > .3, h, np.where(w16 > .05, h16, 0.0)).astype(np.float32); hs = np.where(vv, 0.0, hs)      # valid pixels keep the existing centring
    hs = np.where(hole, gb(hs, 2.0), hs)
    for j in range(25):
        pos = np.clip(C + hs + (j - 12), 0, 2 * C - .001); k0 = np.floor(pos).astype(int); fr = pos - k0
        v = np.take_along_axis(thick, k0[None], 0)[0] * (1 - fr) + np.take_along_axis(thick, (k0 + 1)[None], 0)[0] * fr
        tgt = newst[j, y0:y1, x0:x1]; tgt[hole] = np.clip(v[hole] + .5, 1, 255).astype(np.uint8)
    newV[y0:y1, x0:x1] |= hole; newS[y0:y1, x0:x1] |= (hole & found); hsnap[y0:y1, x0:x1][hole] = hs[hole]
    Qf[:, y0:y1, x0:x1] = np.where(hole[None], pb - hs[None] * nb, pb)
    print(f'region {r} box {y0},{y1},{x0},{x1} hole px {int(hole.sum())} margin corr p12 {cc:.3f} p10 {cc2:.3f} interface found in hole {found[hole].mean():.2f} hs range {hs[hole].min():.1f} {hs[hole].max():.1f}', flush=True)
np.save(out + '_stack.npy', newst)
np.savez_compressed(out + '_geom.npz', Q=Qf.astype(np.float32), N=Nf.astype(np.float16), valid=newV, support=newS, filled=holes, hs=g['hs'])
print('saved', out, 'valid px', int(newV.sum()), 'filled px', int(holes.sum()), 'filled mm2', holes.sum() * 9.362e-3 ** 2)
