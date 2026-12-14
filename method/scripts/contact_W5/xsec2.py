"""xsec2.py : wider oblique cross-sections (row direction x normal) with F1 overlaid and Luc's strokes marked."""
import sys, os, json, numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vol import Vol
K = '/workdir/pommeret/ink0306/prix_out/fable0358_2/'
g = np.load(K + 'keep/F1_geom.npz'); Q = g['Q']; valid = g['valid']; sup = g['support']
V = Vol(sys.argv[1] if len(sys.argv) > 1 else 'keep/volA.npy'); f = np.load('keep/frame0.npz'); o, tr, tc, n = f['o'], f['tr'], f['tc'], f['n']
luc = json.load(open('/people/pommeret/vesuvius/agents_data/remarques_luc/F1_traits_luc_xyz.json'))
LP = np.concatenate([np.array(t['xyz_voxels'])[:, ::-1] for t in luc if t['xyz_voxels']])
A0, A1, B0, B1 = -950, 500, -350, 950
aa, bb = np.meshgrid(np.arange(A0, A1 + 1), np.arange(B0, B1 + 1), indexing='xy')
ys, xs = np.nonzero(valid); P = Q[:, ys, xs].T.astype(np.float64); Sm = sup[ys, xs]
offs = [int(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else [-600, -400, -200, -100, 0, 100, 200, 400, 600, 800]
for off in offs:
    oo = o + off * tc
    pts = oo[None, None] + aa[..., None] * tr[None, None] + bb[..., None] * n[None, None]
    im = V.sample(pts); im = np.clip((im - 40) * 1.6, 0, 255).astype(np.uint8); rgb = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    d = (P - oo) @ tc; m = np.abs(d) < 0.7
    a = ((P[m] - oo) @ tr - A0).round().astype(int); b = ((P[m] - oo) @ n - B0).round().astype(int); s = Sm[m]
    ok = (a >= 0) & (a <= A1 - A0) & (b >= 0) & (b <= B1 - B0)
    rgb[b[ok & s], a[ok & s]] = (0, 255, 255); rgb[b[ok & ~s], a[ok & ~s]] = (0, 140, 255)
    d = (LP - oo) @ tc; m = np.abs(d) < 6
    for p in LP[m]:
        cv2.circle(rgb, (int(round((p - oo) @ tr - A0)), int(round((p - oo) @ n - B0))), 5, (255, 80, 255), 1)
    cv2.putText(rgb, 'off %d' % off, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
    cv2.imwrite('view/xs2_%+04d.png' % off, rgb)
