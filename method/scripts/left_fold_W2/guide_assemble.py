"""guide_assemble.py OUT_chart.npz part1.npz part2.npz ... : assemble section curves into a guide chart P(off, s) at 1 voxel/px
(rows = offset along tc, columns = arc length s along the section curve), with outlier rejection and smoothing across sections."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
out = sys.argv[1]; parts = [np.load(p) for p in sys.argv[2:]]
secs = {}
for z in parts:
    for off in z['offs']: secs[int(off)] = (z['s%+05d' % off], z['P%+05d' % off], z['F%+05d' % off])
offs = np.array(sorted(secs)); step = int(np.median(np.diff(offs))); print('sections', len(offs), offs[0], offs[-1], 'step', step)
SMIN, SMAX = int(os.environ.get('SMIN', -1500)), 2950; ns = SMAX - SMIN + 1
P = np.full((len(offs), ns, 3), np.nan, np.float32); F = np.zeros((len(offs), ns), np.uint8)
for i, off in enumerate(offs):
    s, p, f = secs[off]; m = (s >= SMIN) & (s <= SMAX); P[i, s[m] - SMIN] = p[m]; F[i, s[m] - SMIN] = f[m]
# offsets may be irregular (missing sections): work on a regular index = off/step
io = ((offs - offs[0]) // step).astype(int); nrow = io[-1] + 1
PR = np.full((nrow, ns, 3), np.nan, np.float32); FR = np.zeros((nrow, ns), np.uint8); PR[io] = P; FR[io] = F
# ---- outlier rejection on the left part: compare with the median of the 6 neighbouring sections
ok = np.isfinite(PR[..., 0]); med = np.full_like(PR, np.nan)
for k in range(3):
    stack = np.stack([np.roll(PR[..., k], d, axis=0) for d in (-3, -2, -1, 1, 2, 3)]); 
    for j, d in enumerate((-3, -2, -1, 1, 2, 3)):
        if d > 0: stack[j, :d] = np.nan
        else: stack[j, d:] = np.nan
    with np.errstate(all='ignore'): med[..., k] = np.nanmedian(stack, axis=0)
dev = np.linalg.norm(PR - med, axis=-1); bad = ok & (dev > 30)
# truncate each row's left part at the first bad sample going left from s=0
z0 = -SMIN
for r in range(nrow):
    b = np.nonzero(bad[r, :z0][::-1])[0]
    if len(b): PR[r, :z0 - b[0]] = np.nan; FR[r, :z0 - b[0]] = 0
    b = np.nonzero(bad[r, z0:])[0]
    if len(b): PR[r, z0 + b[0]:] = np.nan; FR[r, z0 + b[0]:] = 0
ok = np.isfinite(PR[..., 0]); print('valid samples', int(ok.sum()), 'rejected', int(bad.sum()))
# ---- normalized smoothing (sigma: 1.2 sections across, 5 voxels along s), then linear upsampling across sections
w = ndi.gaussian_filter(ok.astype(np.float32), (1.2, 5)); PS = np.stack([ndi.gaussian_filter(np.where(ok, PR[..., k], 0), (1.2, 5)) / np.maximum(w, 1e-6) for k in range(3)], -1)
okS = ok & (w > 0.5)
H = (nrow - 1) * step + 1; yy = np.arange(H) / step; i0 = np.minimum(np.floor(yy).astype(int), nrow - 2); fr = (yy - i0)[:, None, None]
G = PS[i0] * (1 - fr) + PS[i0 + 1] * fr; V = okS[i0] & okS[i0 + 1]; Fl = np.maximum(FR[i0], FR[i0 + 1])
G = np.moveaxis(G, -1, 0).astype(np.float32)                    # (3, H, W) zyx
Gs = np.stack([ndi.gaussian_filter(np.where(V, G[k], 0), 6) / np.maximum(ndi.gaussian_filter(V.astype(np.float32), 6), 1e-6) for k in range(3)])
dr = np.stack([ndi.sobel(Gs[k], 0) / 8 for k in range(3)]); dc = np.stack([ndi.sobel(Gs[k], 1) / 8 for k in range(3)])
N = np.cross(dr[::-1], dc[::-1], axisa=0, axisb=0, axisc=0)[::-1]; N /= np.maximum(np.linalg.norm(N, axis=0), 1e-8)
V2 = ndi.binary_erosion(V, iterations=8)
# orientation: +N must point to the air side like F1's N (compare at the anchor column, s=0..200)
K = '/workdir/pommeret/ink0306/prix_out/fable0358_2/'; g = np.load(K + 'keep/F1_geom.npz'); Qf = g['Q']; Nf = g['N'].astype(np.float32)
from scipy.spatial import cKDTree
sub = (slice(None, None, 16), slice(None, None, 16)); vf = g['valid'][sub]; tree = cKDTree(Qf[(slice(None),) + sub][:, vf].T); nf = Nf[(slice(None),) + sub][:, vf].T
yy_, xx_ = np.nonzero(V2[::40, ::40]); pts = G[:, ::40, ::40][:, yy_, xx_].T; d, j = tree.query(pts); near = d < 12
dots = (N[:, ::40, ::40][:, yy_, xx_].T[near] * nf[j[near]]).sum(1); print('points near F1', int(near.sum()), 'median dot with F1 normal', float(np.median(dots)))
if np.median(dots) < 0: N = -N
ls = np.linalg.norm(dc, axis=0)[V2]; lo = np.linalg.norm(dr, axis=0)[V2]; print('metric along s pct', np.percentile(ls, [1, 50, 99]).round(2), 'along off', np.percentile(lo, [1, 50, 99]).round(2))
np.savez_compressed(out, P=G, N=N.astype(np.float16), valid=V2, flag=Fl, off0=int(offs[0]), smin=SMIN)
print('chart', G.shape, 'valid px', int(V2.sum()), 'mm2', V2.sum() * 9.362e-3 ** 2)
