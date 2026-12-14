"""xsec3.py NAME off1,off2,.. label:surf.npz[:key] ... : cross-sections (tr x n plane) with any number of surfaces overlaid.
Each surface file must have a (3,H,W) zyx position field (key P or Q) and a bool mask (valid / support)."""
import sys, os, numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vol import Vol
f = np.load('keep/frame0.npz'); o, tr, tc, n = f['o'], f['tr'], f['tc'], f['n']
vols = [Vol(p) for p in ['keep/volU.npy', 'keep/volD.npy'] if os.path.exists(p.replace('.npy', '_origin.npy'))]
def sample(pts):
    out = np.zeros(pts.shape[:-1], np.float32)
    for V in vols:
        m = np.all((pts >= V.o) & (pts < V.o + np.array(V.a.shape) - 1), axis=-1)
        if m.any(): out[m] = V.sample(pts[m])
    return out
name = sys.argv[1]; offs = [int(v) for v in sys.argv[2].split(',')]
COL = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 160, 0), (0, 128, 255)]
surfs = []
for i, spec in enumerate(sys.argv[3:]):
    parts = spec.split(':'); z = np.load(parts[0]); key = parts[1] if len(parts) > 1 else ('Q' if 'Q' in z.files else 'P'); mk = parts[2] if len(parts) > 2 else 'valid'
    Pm = z[key]; m = z[mk]; ys, xs = np.nonzero(m); P = Pm[:, ys, xs].T.astype(np.float64); surfs.append((P, (P - o) @ tc, COL[i % len(COL)]))
A0, A1, B0, B1 = [int(v) for v in os.environ.get('XS_WIN', '-1100,520,-300,1300').split(',')]
aa, bb = np.meshgrid(np.arange(A0, A1 + 1, dtype=np.float32), np.arange(B0, B1 + 1, dtype=np.float32), indexing='xy')
for off in offs:
    oo = o + off * tc; im = sample(oo[None, None] + aa[..., None] * tr[None, None] + bb[..., None] * n[None, None])
    rgb = cv2.cvtColor(np.clip((im - 40) * 1.6, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for P, d, col in surfs:
        m = np.abs(d - off) < 1.2; a = ((P[m] - oo) @ tr - A0).round().astype(int); b = ((P[m] - oo) @ n - B0).round().astype(int)
        ok = (a >= 1) & (a < A1 - A0) & (b >= 1) & (b < B1 - B0)
        for da in (0, 1):
            for db in (0, 1): rgb[b[ok] + db, a[ok] + da] = col
    cv2.putText(rgb, 'off %d' % off, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
    cv2.imwrite('view/%s_%+05d.png' % (name, off), rgb)
