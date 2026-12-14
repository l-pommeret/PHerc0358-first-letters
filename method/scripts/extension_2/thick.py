"""thick.py TAG y0,y1,x0,x1 : thickness of the lamellae around a box, to tell a whole lamella lying on the sheet from a split surface layer of the sheet.
Slab re-rendered around the guide of stageA in the box. For each node: the measured air faces (air->papyrus, >= 2 voxels of air above) and, for each, the
thickness of papyrus under it down to the next gap (first plane darker than 92 after the face).  Reported for the face explored by fable0358_deroule
(upper face), for the face followed here (lower face), and for all faces of the slab in the box."""
import sys; sys.dont_write_bytecode = True
import pile
from pile import *
tag = sys.argv[1]; y0, y1, x0, x1 = [int(v) for v in sys.argv[2].split(',')]; A = np.load(f'{T0}/keep/A_{tag}.npz'); win = A['win']; half = int(A['half']); stg = 2
sl = (slice((y0 - win[0]) // 2, (y1 - win[0]) // 2), slice((x0 - win[2]) // 2, (x1 - win[2]) // 2)); Pg = A['Pg'][(slice(None),) + sl]; N = A['N'][(slice(None),) + sl]; hf = A['hfin'][sl]; cl = A['cls'][sl]
slab = render_slab(Pg, N, np.ones(hf.shape, bool), half, st=1, B=64); D = slab.shape[0]; G = ndi.gaussian_filter(slab.astype(np.float32), (0, 0.8, 0.8))
e = np.load(f'/workdir/pommeret/ink0306/prix_out/fable0358_deroule/surfaces/states/{tag}x_explo.npz'); Pe = e['P'][:, y0 - win[0]:y1 - win[0]:2, x0 - win[2]:x1 - win[2]:2]; Se = e['S'][y0 - win[0]:y1 - win[0]:2, x0 - win[2]:x1 - win[2]:2]
he = half + np.sum((Pg - np.where(Se, Pe, 0)) * N, axis=0)
def faces_and_thickness(G):
    out = []
    for k in range(3, D - 2):
        c = (G[k - 1] < 100) & (G[k] >= 100) & (G[k - 2] < 92) & (G[k - 3] < 92); yy, xx = np.nonzero(c)
        if not len(yy): continue
        th = np.full(len(yy), np.nan, np.float32); alive = np.ones(len(yy), bool)
        for j in range(1, 30):
            if k + j >= D: break
            v = G[k + j][yy, xx]; hit = alive & (v < 92); th[hit] = j; alive &= ~hit
        out.append((np.full(len(yy), k), yy, xx, th))
    return [np.concatenate([o[i] for o in out]) for i in range(4)]
K, Y, Xx, TH = faces_and_thickness(G)
def rep(name, target, ok):
    m = ok[Y, Xx] & (np.abs(K - target[Y, Xx]) <= 2.0); t = TH[m]; f = np.isfinite(t)
    print('%-34s faces %6d ; papyrus down to the next gap: median %.1f voxels (q25 %.1f, q75 %.1f) ; no gap within 30 voxels: %.0f%%' % (name, m.sum(), np.nanmedian(t) if f.any() else np.nan, np.nanpercentile(t, 25) if f.any() else np.nan, np.nanpercentile(t, 75) if f.any() else np.nan, 100 * (~f).mean() if m.sum() else 0))
rep('upper face (explored surface)', he, Se); rep('lower face (followed here, locked)', hf, cl == 2)
f = np.isfinite(TH); print('all air faces of the slab in the box: %d ; thickness median %.1f (q10 %.1f q25 %.1f q75 %.1f q90 %.1f)' % (len(TH), np.nanmedian(TH), *np.nanpercentile(TH, [10, 25, 75, 90])))
h, _ = np.histogram(TH[f], bins=np.arange(0.5, 21.5, 1)); print('histogram of thicknesses 1..20 voxels:', h.tolist())
