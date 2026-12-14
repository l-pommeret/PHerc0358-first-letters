"""cmp3d.py TAG1 TAG2 [y0,y1,x0,x1 of TAG1 chart] : where do two followed surfaces face each other in 3-D, and how far apart along the normal?
For the nodes of TAG1 (states keep/TAG_state.npz, subsampled 3 px) the nearest node of TAG2 is searched ; kept if less than 3 voxels apart laterally.
Offset > 0 : TAG2 is on the air side of TAG1. Reported by class pair (locked air face = 2, joint = 3, carried = 4, X5b = 0)."""
import sys; sys.dont_write_bytecode = True
from pile import *
from scipy.spatial import cKDTree
t1, t2 = sys.argv[1], sys.argv[2]; a = np.load(f'{T0}/keep/{t1}_state.npz'); b = np.load(f'{T0}/keep/{t2}_state.npz')
def pts(s, step, new_only=True, win=None):
    S = s['S'].copy(); 
    if new_only: S &= s['it'] > 0
    if win is not None:
        y0, y1, x0, x1 = win; w = s['win']; yy, xx = np.meshgrid(np.arange(w[0], w[1]), np.arange(w[2], w[3]), indexing='ij'); S &= (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
    m = np.zeros_like(S); m[::step, ::step] = True; S &= m; ys, xs = np.nonzero(S); return s['P'][:, ys, xs].T, s['cls'][ys, xs], ys + s['win'][0], xs + s['win'][2]
def normals_of(s):
    P = s['P']; S = s['S']; f = S; Pz = np.where(f, P, 0); w = ndi.gaussian_filter(f.astype(np.float32), 3); Q = np.stack([ndi.gaussian_filter(Pz[c], 3) / np.maximum(w, 1e-6) for c in range(3)])
    dy = np.stack([np.gradient(Q[c], axis=0) for c in range(3)]); dx = np.stack([np.gradient(Q[c], axis=1) for c in range(3)]); n = np.cross(dy, dx, axis=0); n /= np.linalg.norm(n, axis=0, keepdims=True) + 1e-9; return (n * float(s['sgn'])).astype(np.float32)
win = [int(v) for v in sys.argv[3].split(',')] if len(sys.argv) > 3 else None
p1, c1, y1_, x1_ = pts(a, 3, True, win); p2, c2, y2_, x2_ = pts(b, 2, False); N2 = normals_of(b); n2 = N2[:, y2_ - b['win'][0], x2_ - b['win'][2]].T
tree = cKDTree(p2); d, i = tree.query(p1, workers=8, distance_upper_bound=40); ok = np.isfinite(d); v = p2[i[ok]] - p1[ok]; nn = n2[i[ok]]; off = np.sum(v * nn, axis=1); lat = np.sqrt(np.maximum(d[ok] ** 2 - off ** 2, 0))
face = lat < 3; off = off[face]; ca = c1[ok][face]; cb = c2[i[ok]][face]; dxc = (x2_[i[ok]] - x1_[ok])[face]; dyc = (y2_[i[ok]] - y1_[ok])[face]
A9 = 9 * MM2
print(f'{t1} vs {t2}: facing area %.1f mm2 ; chart shift x median %.0f px (q25 %.0f q75 %.0f), y median %.0f' % (face.sum() * A9, np.median(dxc), np.percentile(dxc, 25), np.percentile(dxc, 75), np.median(dyc)))
def st(m): return '%.1f mm2 : median %+.1f ; |off|<2 %.0f%% ; 2-6 %.0f%% ; 6-20 above %.0f%% below %.0f%% ; >20 %.0f%%' % (m.sum() * A9, np.median(off[m]), 100 * (np.abs(off[m]) < 2).mean(), 100 * ((np.abs(off[m]) >= 2) & (np.abs(off[m]) < 6)).mean(), 100 * ((off[m] >= 6) & (off[m] < 20)).mean(), 100 * ((off[m] <= -6) & (off[m] > -20)).mean(), 100 * (np.abs(off[m]) >= 20).mean()) if m.sum() > 50 else 'too few'
print('  all        ', st(np.ones(len(off), bool))); print('  locked-air both', st((ca == 2) & (cb == 2))); print('  locked-air vs X5b', st((ca == 2) & (cb == 0))); print('  locked (air/joint) both', st(np.isin(ca, (2, 3)) & np.isin(cb, (2, 3)))); print('  carried involved', st((ca == 4) | (cb == 4)))
h, e = np.histogram(off[np.isin(ca, (2, 3)) & np.isin(cb, (0, 2, 3))], bins=np.arange(-40, 41, 4)); print('  histogram of offsets (locked both, 4-voxel bins from -40):', h.tolist())
