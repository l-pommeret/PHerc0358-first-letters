"""xsec_gen.py NAME GEOM.npz y,x [halfwidth] : cross-section of the CT ALONG THE COLUMNS of a flattened chart, through chart pixel (y, x):
plane spanned by the local column direction (dQ/dy) and the local surface normal. The surface (key Q, mask support) is overlaid."""
import sys, os, numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vol import Vol
name = sys.argv[1]; g = np.load(sys.argv[2]); y, x = map(int, sys.argv[3].split(',')); hw = int(sys.argv[4]) if len(sys.argv) > 4 else 900
Q = g['Q']; S = g['support']; o = Q[:, y, x].astype(np.float64)
u = (Q[:, y + 80, x] - Q[:, y - 80, x]).astype(np.float64); u /= np.linalg.norm(u); w = (Q[:, y, x + 80] - Q[:, y, x - 80]).astype(np.float64); w /= np.linalg.norm(w)
n = np.cross(u, w); n /= np.linalg.norm(n); Nref = g['N'][:, y, x].astype(np.float64)
if n @ Nref < 0: n = -n                               # +n = air side
vols = [Vol(p) for p in ['keep/volU.npy', 'keep/volD.npy', 'keep/volE.npy'] if os.path.exists(p.replace('.npy', '_origin.npy'))]
def sample(pts):
    out = np.zeros(pts.shape[:-1], np.float32); done = np.zeros(pts.shape[:-1], bool)
    for V in vols:
        m = ~done & np.all((pts >= V.o) & (pts < V.o + np.array(V.a.shape) - 1), axis=-1)
        if m.any(): out[m] = V.sample(pts[m]); done |= m
    return out
A0, A1, B0, B1 = -hw, hw, -350, 350
aa, bb = np.meshgrid(np.arange(A0, A1 + 1, dtype=np.float32), np.arange(B0, B1 + 1, dtype=np.float32), indexing='xy')
im = sample(o[None, None] + aa[..., None] * u[None, None] + bb[..., None] * n[None, None]); rgb = cv2.cvtColor(np.clip((im - 40) * 1.6, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
ys, xs = np.nonzero(S); P = Q[:, ys, xs].T.astype(np.float64) - o; d = P @ w; m = np.abs(d) < 1.2
a = (P[m] @ u - A0).round().astype(int); b = (P[m] @ n - B0).round().astype(int); ok = (a >= 1) & (a < A1 - A0) & (b >= 1) & (b < B1 - B0)
for da in (0, 1):
    for db in (0, 1): rgb[b[ok] + db, a[ok] + da] = (0, 255, 255)
cv2.putText(rgb, 'column section through chart (y=%d, x=%d); right = down the columns; air side = down' % (y, x), (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
cv2.imwrite('view/%s.png' % name, rgb); print('view/%s.png' % name, rgb.shape, 'origin zyx', o.round(0), 'u', u.round(2), 'n', n.round(2))
