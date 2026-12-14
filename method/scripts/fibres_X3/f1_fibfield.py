"""f1_fibfield.py STACK.npy INKMAP.npz OUT.npz [block=256] [step=64] : direction field of the HORIZONTAL fibre family (recto fibres, along the rows of writing)
on a flattened stack, from the CT alone: structure tensor of planes 13-14 and 15-16 (1 to 4 voxels under the interface), restricted to lines within +-35 deg
of the chart x axis and re-centred twice on the local estimate (+-20 deg). The pixels of the ink map above 0.42 (dilated by 6 px) are EXCLUDED, so that no
stroke of writing can steer the geometry. Output on the block grid: angle (deg, 0 = +x, negative = rising to the right), weight, block centres."""
import sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/people/pommeret/vesuvius/agents/fable0358_flanc2/scripts')
from scipy import ndimage as ndi
st = np.load(sys.argv[1], mmap_mode='r'); ink = np.nan_to_num(np.load(sys.argv[2])['array'].astype(np.float32)); out = sys.argv[3]
B = int(sys.argv[4]) if len(sys.argv) > 4 else 256; S = int(sys.argv[5]) if len(sys.argv) > 5 else 64
valid = np.asarray(st[12]) > 0; H, W = valid.shape; noink = ~ndi.binary_dilation(ink[:H, :W] > 0.42, iterations=6)
if len(sys.argv) > 6: noink &= ~ndi.binary_dilation(np.load(sys.argv[6])[:H, :W], iterations=8)          # optional: pixels to leave out (patches that cannot be flattened: crumpled CT, no fibre direction there)
acc = {}
def tens(pl):
    img = np.asarray(st[pl[0]:pl[1] + 1]).astype(np.float32).mean(0)
    g = ndi.gaussian_filter(np.where(valid, img, 0), 2.0) / np.maximum(ndi.gaussian_filter(valid.astype(np.float32), 2.0), 1e-3)
    gy = ndi.sobel(g, 0) / 8; gx = ndi.sobel(g, 1) / 8; m = ndi.binary_erosion(valid, iterations=8) & noink
    w = np.hypot(gx, gy); w = np.minimum(w, np.percentile(w[m], 99)) * m; phi = np.arctan2(gy, gx) + np.pi / 2      # line direction
    return w, phi, m
ws = []; ph = []
for pl in ((13, 14), (15, 16)):
    w, phi, m = tens(pl); ws.append(w); ph.append(phi)
ys = np.arange(0, H - B + 1, S); xs = np.arange(0, W - B + 1, S); A = np.full((len(ys), len(xs)), np.nan, np.float32); Wt = np.zeros(A.shape, np.float32)
def est(sl, c, half):
    num = 0j; den = 0.0; tot = 0.0
    for w, phi in zip(ws, ph):
        ww = w[sl]; d = ((np.degrees(phi[sl]) - c + 90) % 180) - 90; s = np.abs(d) < half
        num += (ww[s] * np.exp(2j * np.radians(d[s]))).sum(); den += ww[s].sum(); tot += ww.sum()
    if den <= 0: return None
    return c + np.degrees(np.angle(num)) / 2, abs(num) / den, den / max(tot, 1e-9)
for i, y in enumerate(ys):
    for j, x in enumerate(xs):
        sl = (slice(y, y + B), slice(x, x + B)); cov = m[sl].mean()
        if cov < 0.35: continue
        r = est(sl, 0.0, 35.0)
        if r is None: continue
        for it in range(3):
            r2 = est(sl, r[0], 20.0)
            if r2 is None: break
            r = r2
        A[i, j] = r[0]; Wt[i, j] = cov * r[1] * r[2]
np.savez_compressed(out, angle=A, weight=Wt, ys=ys + B // 2, xs=xs + B // 2, block=B, step=S)
ok = np.isfinite(A); print('fibre field', A.shape, 'blocks', int(ok.sum()), 'angle pct 5/25/50/75/95', np.percentile(A[ok], [5, 25, 50, 75, 95]).round(2), 'weight median %.3f' % np.median(Wt[ok]))
