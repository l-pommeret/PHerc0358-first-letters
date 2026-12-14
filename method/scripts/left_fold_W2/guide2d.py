"""guide2d.py OUT.npz off0,off1,step [--snap] : in each cross-section (plane spanned by tr and n at offset `off` along tc),
follow the lamella carrying F1 leftwards from an anchor on F1 (a ~ +150) by integrating the 2D orientation field (structure tensor),
optionally snapping to the papyrus->air falling edge on the +n side. Writes polylines (in a,b section coordinates)."""
import sys, os, numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from vol import Vol
K = '/workdir/pommeret/ink0306/prix_out/fable0358_2/'
g = np.load(K + 'keep/F1_geom.npz'); Q = g['Q']; valid = g['valid']; sup = g['support']
f = np.load('keep/frame0.npz'); o, tr, tc, n = f['o'], f['tr'], f['tc'], f['n']
vols = [Vol(p) for p in ['keep/volA.npy', 'keep/volB.npy'] if os.path.exists(p) and os.path.exists(p.replace('.npy', '_origin.npy'))]
def sample(pts):
    out = np.zeros(pts.shape[:-1], np.float32)
    for V in vols:
        lo = V.o; hi = V.o + np.array(V.a.shape)
        m = np.all((pts >= lo) & (pts < hi - 1), axis=-1)
        if m.any(): out[m] = V.sample(pts[m])
    return out
out = sys.argv[1]; o0, o1, st = map(int, sys.argv[2].split(',')); snap = '--snap' in sys.argv; view = '--view' in sys.argv
A0, A1, B0, B1 = -1000, 520, -300, 1250; ANCH = 150.0
aa, bb = np.meshgrid(np.arange(A0, A1 + 1, dtype=np.float32), np.arange(B0, B1 + 1, dtype=np.float32), indexing='xy')
ys, xs = np.nonzero(valid); P = Q[:, ys, xs].T.astype(np.float64); Sm = sup[ys, xs]; dall = (P - o) @ tc
res = {}
for off in range(o0, o1 + 1, st):
    oo = o + off * tc
    im = sample(oo[None, None] + aa[..., None] * tr[None, None] + bb[..., None] * n[None, None])
    inside = im > 0
    gs = ndi.gaussian_filter(im, 1.2); gy = ndi.sobel(gs, 0) / 8; gx = ndi.sobel(gs, 1) / 8
    Jxx = ndi.gaussian_filter(gx * gx, 5); Jxy = ndi.gaussian_filter(gx * gy, 5); Jyy = ndi.gaussian_filter(gy * gy, 5)
    m = np.abs(dall - off) < 0.7; pa = (P[m] - oo) @ tr; pb = (P[m] - oo) @ n; ps = Sm[m]
    ok = (np.abs(pa - ANCH) < 40)
    if ok.sum() < 5: print('off', off, 'no anchor'); continue
    # anchor: median b of F1 points near a=ANCH (prefer supported)
    sel = ok & ps if (ok & ps).sum() >= 5 else ok
    i0 = np.argmin(np.abs(pa[sel] - ANCH)); pt = np.array([pa[sel][i0], pb[sel][i0]], np.float64)
    def tang(p, dprev):
        c = [np.array([[p[1] - B0], [p[0] - A0]])]
        jxx = ndi.map_coordinates(Jxx, c[0], order=1)[0]; jxy = ndi.map_coordinates(Jxy, c[0], order=1)[0]; jyy = ndi.map_coordinates(Jyy, c[0], order=1)[0]
        th = 0.5 * np.arctan2(2 * jxy, jxx - jyy); t = np.array([-np.sin(th), np.cos(th)])   # tangent (a,b), perpendicular to dominant gradient
        return t if t @ dprev >= 0 else -t
    d = np.array([-1.0, 0.0]); line = [pt.copy()]; flag = [1]
    for k in range(2600):
        t1 = tang(pt, d); t2 = tang(pt + 0.5 * t1, t1); new = pt + t2; d = t2; sn = 0
        if not (A0 + 8 < new[0] < A1 - 8 and B0 + 8 < new[1] < B1 - 8): break
        if not inside[int(round(new[1] - B0)), int(round(new[0] - A0))]: break
        if snap:
            # normal pointing to the air side: rotate tangent so that it matches +n side continuity (initially +b)
            nn = np.array([-d[1], d[0]]);
            if k == 0: sgn = 1.0 if nn[1] > 0 else -1.0
            nn = nn * sgn; ts = np.arange(-4, 4.01, 0.5)
            pr = ndi.map_coordinates(gs, [new[1] + ts * nn[1] - B0, new[0] + ts * nn[0] - A0], order=1)
            c = np.nonzero((pr[:-1] >= 100) & (pr[1:] < 100))[0]
            if len(c):
                tt = ts[c] + 0.5 * (pr[c] - 100) / np.maximum(pr[c] - pr[c + 1], 1e-3); j = np.argmin(np.abs(tt))
                if abs(tt[j]) <= 2.0: new = new + np.clip(tt[j], -1.0, 1.0) * nn; sn = 1
        pt = new; line.append(pt.copy()); flag.append(sn)
    line = np.array(line); res[off] = line
    print('off', off, 'anchor', line[0].round(1), 'len', len(line), 'end', line[-1].round(0), 'snapped', int(np.sum(flag)), flush=True)
    if view:
        rgb = cv2.cvtColor(np.clip((im - 40) * 1.6, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        ia = (pa - A0).round().astype(int); ib = (pb - B0).round().astype(int); k = (ia >= 0) & (ia <= A1 - A0) & (ib >= 0) & (ib <= B1 - B0)
        rgb[ib[k], ia[k]] = (0, 255, 255)
        la = (line[:, 0] - A0).round().astype(int); lb = (line[:, 1] - B0).round().astype(int); fl = np.array(flag) > 0
        rgb[lb[fl], la[fl]] = (0, 255, 0); rgb[lb[~fl], la[~fl]] = (255, 0, 255)
        cv2.imwrite('view/g2d_%s_%+05d.png' % ('snap' if snap else 'free', off), rgb)
np.savez(out, offs=np.array(sorted(res)), **{'L%+05d' % k: v for k, v in res.items()}, frame=np.array([A0, A1, B0, B1]))
