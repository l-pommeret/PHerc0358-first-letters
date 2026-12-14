"""f3_rechart.py FIBFLAT.npz GEOM.npz LABELS.npz OUT_geom.npz [--pad 160] [--light] : new 1 px/voxel chart from the node coordinates (u, v) of f2_fibflat.py.
The displacement (u - x, v - y) of the nodes is a smooth field on each side of the hinge; it is interpolated (cubic) to every half-pixel of the source chart,
separately for the flank side and for the W5 side (each field is extended into the other side by its nearest node, so that nothing is interpolated across
the cut), and each source sample is dropped on the new chart.  The new chart stores, for each of its pixels, the source-chart coordinates (srcx, srcy), then
the 3-D position Q (zyx, bilinear in the source field), support (measured interface), src, kind.  Where two parts of the sheet land on the same pixel (overlap),
W5 keeps the pixel and the overlap is counted.  Canvas: source canvas padded: new pixel (X, Y) has chart coordinates (u, v) = (X - pad, Y - pad)."""
import sys, argparse, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
ap = argparse.ArgumentParser(); ap.add_argument('ff'); ap.add_argument('geom'); ap.add_argument('labels'); ap.add_argument('out'); ap.add_argument('--pad', type=int, default=160); ap.add_argument('--light', action='store_true'); a = ap.parse_args()
f = np.load(a.ff); st = int(f['step']); ny, nx = f['ny'], f['nx']; keep = f['keep']; g = np.load(a.geom); valid = g['valid']; H, W = valid.shape; lb = np.load(a.labels); src = lb['src']; kind = lb['kind']
cut = f['cutmask']; ok_src = valid & ~cut
h, w = (H - 1) // st + 1, (W - 1) // st + 1; DU = np.full((h, w), np.nan, np.float32); DV = np.full((h, w), np.nan, np.float32); DU[ny[keep], nx[keep]] = f['u'][keep] - nx[keep] * st; DV[ny[keep], nx[keep]] = f['v'][keep] - ny[keep] * st
side_px = np.where((src == 2) | ((src == 3) & (kind == 1)), 2, 1).astype(np.uint8); side_n = side_px[::st, ::st][:h, :w]; kn = np.isfinite(DU)
fields = {}
for s in (1, 2):
    m = kn & (side_n == s); ii = ndi.distance_transform_edt(~m, return_distances=False, return_indices=True); fields[s] = (DU[ii[0], ii[1]], DV[ii[0], ii[1]], ndi.distance_transform_edt(~m))
pad = a.pad; Hn, Wn = H + 2 * pad, W + 2 * pad; sx = np.zeros((Hn, Wn), np.float32); sy = np.zeros((Hn, Wn), np.float32); cnt = np.zeros((Hn, Wn), np.float32); owner = np.zeros((Hn, Wn), np.uint8); ovl = 0
for s in (1, 2):                                          # W5 side first: it owns the pixels it reaches
    du, dv, dist = fields[s]
    for y0 in range(0, H, 256):
        ys = np.arange(y0 * 2, min(H, y0 + 256) * 2) / 2.0 + 0.25 - 0.5 + 0.0; xs = np.arange(0, W * 2) / 2.0 - 0.25
        yy, xx = np.meshgrid(ys, xs, indexing='ij'); iy = np.clip(np.round(yy).astype(int), 0, H - 1); ix = np.clip(np.round(xx).astype(int), 0, W - 1)
        sel = ok_src[iy, ix] & (side_px[iy, ix] == s)
        if not sel.any(): continue
        yy, xx = yy[sel], xx[sel]; gy, gx = yy / st, xx / st
        near = ndi.map_coordinates(dist, [gy, gx], order=1, mode='nearest') <= 2.5                      # at most two rings of nodes beyond the solved ones
        yy, xx, gy, gx = yy[near], xx[near], gy[near], gx[near]
        uu = xx + ndi.map_coordinates(du, [gy, gx], order=3, mode='nearest') + pad; vv = yy + ndi.map_coordinates(dv, [gy, gx], order=3, mode='nearest') + pad
        X = np.round(uu).astype(np.int64); Y = np.round(vv).astype(np.int64); ok = (X >= 0) & (X < Wn) & (Y >= 0) & (Y < Hn); X, Y, xx, yy = X[ok], Y[ok], xx[ok], yy[ok]
        free = (owner[Y, X] == 0) | (owner[Y, X] == s); ovl += int((~free).sum()); X, Y, xx, yy = X[free], Y[free], xx[free], yy[free]
        np.add.at(sx, (Y, X), xx); np.add.at(sy, (Y, X), yy); np.add.at(cnt, (Y, X), 1)
    owner[(cnt > 0) & (owner == 0)] = s
m = cnt > 0; sx[m] /= cnt[m]; sy[m] /= cnt[m]
hole = ndi.binary_closing(m, iterations=1) & ~m
if hole.any():
    wsum = ndi.uniform_filter(m.astype(np.float32), 3); fx = ndi.uniform_filter(sx * m, 3) / np.maximum(wsum, 1e-6); fy = ndi.uniform_filter(sy * m, 3) / np.maximum(wsum, 1e-6); sx[hole] = fx[hole]; sy[hole] = fy[hole]; m |= hole
vnew = m & (ndi.map_coordinates(ok_src.astype(np.float32), [sy, sx], order=1, mode='constant', cval=0) > 0.999)
print('new chart', (Hn, Wn), 'valid mm2 %.1f (source %.1f, cut %.1f) ; samples landing on a pixel already owned by the other side: %d (%.2f mm2)' % (vnew.sum() * 9.362e-3 ** 2, valid.sum() * 9.362e-3 ** 2, (valid & cut).sum() * 9.362e-3 ** 2, ovl, ovl / 4.0 * 9.362e-3 ** 2))
out = dict(valid=vnew, srcx=np.where(vnew, sx, np.nan).astype(np.float32), srcy=np.where(vnew, sy, np.nan).astype(np.float32), pad=pad)
out['src'] = np.where(vnew, ndi.map_coordinates(src, [sy, sx], order=0, mode='nearest'), 0).astype(np.uint8)
if not a.light:
    Q = g['Q'].astype(np.float32); out['Q'] = np.stack([np.where(vnew, ndi.map_coordinates(Q[i], [sy, sx], order=1, mode='nearest'), 0) for i in range(3)]).astype(np.float32)
    out['support'] = vnew & (ndi.map_coordinates(g['support'].astype(np.uint8), [sy, sx], order=0, mode='nearest') > 0); out['kind'] = np.where(vnew, ndi.map_coordinates(kind, [sy, sx], order=0, mode='nearest'), 0).astype(np.uint8)
np.savez_compressed(a.out, **out); print('RECHART_DONE', a.out)
