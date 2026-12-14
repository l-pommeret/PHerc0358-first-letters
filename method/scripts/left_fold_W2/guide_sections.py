"""guide_sections.py OUT.npz off0,off1,step : for each offset `off` along tc, build the section curve of the sheet in the plane (tr, n):
 right part (s>=0) = level curve off=const of the F1 surface from chart column XANCH to the right; left part (s<0) = streamline of the
 2D orientation field from the anchor, snapped to the papyrus->air falling edge on the air side where it exists.
 Output per section: 3D points (zyx) sampled at unit arc length, flags (2 = F1 measured, 1 = snapped edge, 0 = free streamline)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from vol import Vol
K = '/workdir/pommeret/ink0306/prix_out/fable0358_2/'
g = np.load(K + 'keep/F1_geom.npz'); Q = g['Q']; valid = g['valid']; sup = g['support']
f = np.load('keep/frame0.npz'); o, tr, tc, n = f['o'], f['tr'], f['tc'], f['n']
vols = [Vol(p) for p in ['keep/volU.npy', 'keep/volD.npy'] if os.path.exists(p.replace('.npy', '_origin.npy'))]
def sample(pts):
    out = np.zeros(pts.shape[:-1], np.float32)
    for V in vols:
        m = np.all((pts >= V.o) & (pts < V.o + np.array(V.a.shape) - 1), axis=-1)
        if m.any(): out[m] = V.sample(pts[m])
    return out
out = sys.argv[1]; o0, o1, st = map(int, sys.argv[2].split(',')); XANCH = int(sys.argv[3]) if len(sys.argv) > 3 else 750
A0, A1, B0, B1 = -1750, 520, -300, 1500
aa, bb = np.meshgrid(np.arange(A0, A1 + 1, dtype=np.float32), np.arange(B0, B1 + 1, dtype=np.float32), indexing='xy')
H, W = valid.shape
D = np.tensordot(tc.astype(np.float32), Q - o.astype(np.float32)[:, None, None], axes=1)      # offset along tc for every F1 chart pixel
res = {}
for off in range(o0, o1 + 1, st):
    # ---- right part: level curve of D in the F1 chart, columns XANCH..W-1
    below = D[:, XANCH:] < off; yi = below.sum(0).astype(int)        # first row with D >= off (D ~ monotone in y)
    xs = np.arange(XANCH, W); ok = (yi >= 1) & (yi < H)
    y0 = np.clip(yi - 1, 0, H - 1); y1 = np.clip(yi, 0, H - 1); d0 = D[y0, xs]; d1 = D[y1, xs]; fr = np.clip((off - d0) / np.maximum(d1 - d0, 1e-3), 0, 1)
    ok &= valid[y0, xs] & valid[y1, xs] & (np.abs(d1 - d0) < 3)
    Pr = Q[:, y0, xs] * (1 - fr) + Q[:, y1, xs] * fr; Sr = sup[y0, xs] & ok
    if ok[:30].sum() < 20: print('off', off, 'no anchor at column', XANCH, flush=True); continue
    # keep the connected run of valid columns from the anchor, bridging gaps up to 250 columns by linear interpolation
    idx = np.nonzero(ok)[0]; gaps = np.diff(idx); stop = np.nonzero(gaps > 250)[0]; last = idx[stop[0]] if len(stop) else idx[-1]
    xs_r = np.arange(idx[0], last + 1); Pr2 = np.stack([np.interp(xs_r, idx, Pr[k, idx]) for k in range(3)], 1); meas = np.interp(xs_r, idx, Sr[idx].astype(float)) > 0.5
    meas &= ok[xs_r]
    sr = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pr2, axis=0), axis=1))]
    # ---- left part: 2D streamline in the section
    oo = o + off * tc
    im = sample(oo[None, None] + aa[..., None] * tr[None, None] + bb[..., None] * n[None, None]); inside = im > 0
    gs = ndi.gaussian_filter(im, 1.2); gy = ndi.sobel(gs, 0) / 8; gx = ndi.sobel(gs, 1) / 8
    Jxx = ndi.gaussian_filter(gx * gx, 5); Jxy = ndi.gaussian_filter(gx * gy, 5); Jyy = ndi.gaussian_filter(gy * gy, 5)
    p0 = Pr2[0] - oo; pt = np.array([p0 @ tr, p0 @ n], np.float64)
    q1 = Pr2[min(40, len(Pr2) - 1)] - oo; d = pt - np.array([q1 @ tr, q1 @ n]); d /= max(np.linalg.norm(d), 1e-6)     # initial direction: away from the right part
    def tang(p, dprev):
        c = np.array([[p[1] - B0], [p[0] - A0]])
        jxx = ndi.map_coordinates(Jxx, c, order=1)[0]; jxy = ndi.map_coordinates(Jxy, c, order=1)[0]; jyy = ndi.map_coordinates(Jyy, c, order=1)[0]
        th = 0.5 * np.arctan2(2 * jxy, jxx - jyy); t = np.array([-np.sin(th), np.cos(th)])
        return t if t @ dprev >= 0 else -t
    line = [pt.copy()]; flag = [1]; sgn = None; turn = 0.0
    for k in range(3600):
        t1 = tang(pt, d); t2 = tang(pt + 0.5 * t1, t1)
        if t2 @ d < 0.5: break                                   # orientation field turns too sharply (tight hinge): stop
        new = pt + t2; d = t2; sn = 0
        if not (A0 + 8 < new[0] < A1 - 8 and B0 + 8 < new[1] < B1 - 8): break
        if not inside[int(round(new[1] - B0)), int(round(new[0] - A0))]: break
        nn = np.array([-d[1], d[0]])
        if sgn is None: sgn = 1.0 if nn[1] > 0 else -1.0
        nn = nn * sgn; ts = np.arange(-4, 4.01, 0.5)
        pr = ndi.map_coordinates(gs, [new[1] + ts * nn[1] - B0, new[0] + ts * nn[0] - A0], order=1)
        c = np.nonzero((pr[:-1] >= 100) & (pr[1:] < 100))[0]
        if len(c):
            tt = ts[c] + 0.5 * (pr[c] - 100) / np.maximum(pr[c] - pr[c + 1], 1e-3); j = np.argmin(np.abs(tt))
            if abs(tt[j]) <= 2.0: new = new + np.clip(tt[j], -1.0, 1.0) * nn; sn = 1
        pt = new; line.append(pt.copy()); flag.append(sn)
    line = np.array(line); flag = np.array(flag)
    Pl = oo[None] + line[:, :1] * tr[None] + line[:, 1:2] * n[None]
    sl = -np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pl, axis=0), axis=1))]
    # ---- resample at unit arc length
    sL = np.arange(-int(-sl[-1]), 0); PL = np.stack([np.interp(-sL, -sl, Pl[:, k]) for k in range(3)], 1); FL = np.interp(-sL, -sl, flag.astype(float)) > 0.5
    sR = np.arange(0, int(sr[-1]) + 1); PR = np.stack([np.interp(sR, sr, Pr2[:, k]) for k in range(3)], 1); FR = np.interp(sR, sr, meas.astype(float)) > 0.5
    res[off] = (np.r_[sL, sR].astype(np.int32), np.r_[PL, PR].astype(np.float32), np.r_[FL.astype(np.uint8), FR.astype(np.uint8) * 2])
    print('off', off, 's range', sL[0] if len(sL) else 0, sR[-1], 'left snapped frac', round(float(FL.mean()), 2) if len(FL) else None, 'left end a,b', line[-1].round(0), flush=True)
np.savez_compressed(out, offs=np.array(sorted(res)), **{'s%+05d' % k: v[0] for k, v in res.items()}, **{'P%+05d' % k: v[1] for k, v in res.items()}, **{'F%+05d' % k: v[2] for k, v in res.items()})
