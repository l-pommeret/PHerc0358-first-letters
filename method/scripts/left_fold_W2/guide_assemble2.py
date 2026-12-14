"""guide_assemble2.py OUT_chart.npz F1CURVES.npz STREAM_part*.npz : guide chart P(off, s): F1 level curves everywhere, replaced on the left
(s<0) by the fold-following streamlines for the rows where these are consistent (offsets TONGUE0..TONGUE1)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
out = sys.argv[1]; zf = np.load(sys.argv[2]); parts = [np.load(p) for p in sys.argv[3:]]
T0, T1 = int(os.environ.get('TONGUE0', -300)), int(os.environ.get('TONGUE1', 260)); SMIN, SMAX = int(os.environ.get('SMIN', -1500)), 2950; ns = SMAX - SMIN + 1; z0 = -SMIN
offs = np.arange(-976, 1761, 16); step = 16; nrow = len(offs); row = {int(o): i for i, o in enumerate(offs)}
PF = np.full((nrow, ns, 3), np.nan, np.float32); FF = np.zeros((nrow, ns), np.uint8)
for off in zf['offs']:
    s = zf['s%+05d' % off]; m = (s >= SMIN) & (s <= SMAX); PF[row[int(off)], s[m] - SMIN] = zf['P%+05d' % off][m]; FF[row[int(off)], s[m] - SMIN] = zf['F%+05d' % off][m]
PS = np.full((nrow, ns, 3), np.nan, np.float32); FS = np.zeros((nrow, ns), np.uint8)
for z in parts:
    for off in z['offs']:
        if int(off) not in row: continue
        s = z['s%+05d' % off]; m = (s >= SMIN) & (s < 0); PS[row[int(off)], s[m] - SMIN] = z['P%+05d' % off][m]; FS[row[int(off)], s[m] - SMIN] = z['F%+05d' % off][m]
ok = np.isfinite(PS[..., 0]); med = np.full_like(PS, np.nan)
for k in range(3):
    stack = np.stack([np.roll(PS[..., k], d, axis=0) for d in (-3, -2, -1, 1, 2, 3)])
    for j, d in enumerate((-3, -2, -1, 1, 2, 3)):
        if d > 0: stack[j, :d] = np.nan
        else: stack[j, d:] = np.nan
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore'); med[..., k] = np.nanmedian(stack, axis=0)
bad = ok & (np.linalg.norm(PS - med, axis=-1) > 30)
for r in range(nrow):
    b = np.nonzero(bad[r, :z0][::-1])[0]
    if len(b): PS[r, :z0 - b[0]] = np.nan; FS[r, :z0 - b[0]] = 0
PR = PF.copy(); FR = FF.copy(); used = []
for r, off in enumerate(offs):
    if T0 <= off <= T1:
        v = np.isfinite(PS[r, :z0, 0]); L = int(v.sum())
        if L >= 300: PR[r, :z0] = PS[r, :z0]; FR[r, :z0] = FS[r, :z0]; used.append((int(off), L))
print('rows using the streamline on the left:', used)
ok = np.isfinite(PR[..., 0])
w = ndi.gaussian_filter(ok.astype(np.float32), (1.2, 5)); PSm = np.stack([ndi.gaussian_filter(np.where(ok, PR[..., k], 0), (1.2, 5)) / np.maximum(w, 1e-6) for k in range(3)], -1)
okS = ok & (w > 0.5)
H = (nrow - 1) * step + 1; yy = np.arange(H) / step; i0 = np.minimum(np.floor(yy).astype(int), nrow - 2); fr = (yy - i0)[:, None, None]
G = PSm[i0] * (1 - fr) + PSm[i0 + 1] * fr; V = okS[i0] & okS[i0 + 1]; Fl = np.maximum(FR[i0], FR[i0 + 1]); G = np.moveaxis(G, -1, 0).astype(np.float32)
Gs = np.stack([ndi.gaussian_filter(np.where(V, G[k], 0), 6) / np.maximum(ndi.gaussian_filter(V.astype(np.float32), 6), 1e-6) for k in range(3)])
dr = np.stack([ndi.sobel(Gs[k], 0) / 8 for k in range(3)]); dc = np.stack([ndi.sobel(Gs[k], 1) / 8 for k in range(3)])
N = np.cross(dr[::-1], dc[::-1], axisa=0, axisb=0, axisc=0)[::-1]; N /= np.maximum(np.linalg.norm(N, axis=0), 1e-8); V2 = ndi.binary_erosion(V, iterations=8)
K = '/workdir/pommeret/ink0306/prix_out/fable0358_2/'; g = np.load(K + 'keep/F1_geom.npz'); sub = (slice(None, None, 16), slice(None, None, 16)); vf = g['valid'][sub]
tree = cKDTree(g['Q'][(slice(None),) + sub][:, vf].T); nf = g['N'].astype(np.float32)[(slice(None),) + sub][:, vf].T
yy_, xx_ = np.nonzero(V2[::40, ::40]); d, j = tree.query(G[:, ::40, ::40][:, yy_, xx_].T); near = d < 12
dots = (N[:, ::40, ::40][:, yy_, xx_].T[near] * nf[j[near]]).sum(1); print('median dot with F1 normal', float(np.median(dots)))
if np.median(dots) < 0: N = -N
np.savez_compressed(out, P=G, N=N.astype(np.float16), valid=V2, flag=Fl, off0=int(offs[0]), smin=SMIN)
print('chart', G.shape, 'valid px', int(V2.sum()), 'mm2', V2.sum() * 9.362e-3 ** 2)
