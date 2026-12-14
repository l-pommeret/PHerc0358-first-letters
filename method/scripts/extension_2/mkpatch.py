"""mkpatch.py STATE.npz OUT.npz PATCH(y0,y1,x0,x1 chart px) ROI(python expr of yy, xx chart px) [--shift d] :
state for the ordered return test.  Only the patch of the followed surface is kept as known (it = 0) ; the follower is then free in ROI.
--shift d : witness. Instead of the followed face, seed the first lamella face found between |d|-5 and |d|+14 voxels ABOVE (d > 0, air side) or BELOW (d < 0) the patch
(air->papyrus crossings or joints found in a slab rendered around the patch ; the largest coherent piece is kept)."""
from lib import *
import argparse, grow
ap = argparse.ArgumentParser(); ap.add_argument('state'); ap.add_argument('out'); ap.add_argument('patch'); ap.add_argument('roi'); ap.add_argument('--shift', type=float, default=0.0); ap.add_argument('--cert', default=''); ap.add_argument('--crop', action='store_true'); a = ap.parse_args()
s = dict(np.load(a.state)); win = s['win']; P = s['P']; S = s['S']; H, W = S.shape; sgn = float(s['sgn'])
y0, y1, x0, x1 = map(int, a.patch.split(',')); m = np.zeros((H, W), bool); m[max(0, y0 - win[0]):max(0, y1 - win[0]), max(0, x0 - win[2]):max(0, x1 - win[2])] = True; keep = S & m
if a.cert: keep &= np.load(a.cert)['linked']
yy, xx = np.meshgrid(np.arange(win[0], win[1]), np.arange(win[2], win[3]), indexing='ij'); roi = np.broadcast_to(eval(a.roi), (H, W)).copy()
Pn = np.full_like(P, np.nan); Pn[:, keep] = P[:, keep]; Sn = keep.copy()
if a.shift != 0:
    half = 40; Pc = np.where(keep, P, np.nan); N = grow.normals(np.where(S, P, np.nan), sgn); st, (r0, r1, q0, q1) = grow.render(np.nan_to_num(P), N, keep, half); X, C, G = grow.candidates(st); D = st.shape[0]
    d = a.shift; tgt = half - d      # depth index of the wanted face (index increases into the papyrus; air side = smaller index)
    lo_, hi_ = (half - abs(d) - 14, half - abs(d) + 5) if d > 0 else (half + abs(d) - 5, half + abs(d) + 14)
    Xc = np.where((X >= lo_) & (X <= hi_), X, np.nan); dist = np.abs(Xc - (half - 6 * np.sign(d)))    # nearest face beyond 6 voxels
    k = np.nanargmin(np.where(np.isfinite(dist), dist, 1e9), axis=2); hsel = np.take_along_axis(Xc, k[..., None], axis=2)[..., 0]
    med = ndi.median_filter(np.nan_to_num(hsel, nan=-99), 9); ok = np.isfinite(hsel) & (np.abs(hsel - med) < 2.0)
    lab, n = ndi.label(ok); 
    if n == 0: print('no witness face'); sys.exit(1)
    big = np.argmax(ndi.sum(ok, lab, range(1, n + 1))) + 1; ok = lab == big
    Pn[:] = np.nan; Sn[:] = False; Hs, Ws = ok.shape
    ys, xs = np.nonzero(ok); Y = r0 + ys * 2; Xq = q0 + xs * 2; inb = (Y < H) & (Xq < W); Y, Xq, ys, xs = Y[inb], Xq[inb], ys[inb], xs[inb]; inb = keep[Y, Xq]; Y, Xq, ys, xs = Y[inb], Xq[inb], ys[inb], xs[inb]
    Pw = P[:, Y, Xq] - (hsel[ys, xs] - half)[None] * N[:, Y, Xq]
    for dy in (0, 1):
        for dx in (0, 1):
            yy2 = np.clip(Y + dy, 0, H - 1); xx2 = np.clip(Xq + dx, 0, W - 1); Pn[:, yy2, xx2] = Pw; Sn[yy2, xx2] = True
    print('witness face: median shift %.1f voxels (asked %+.0f), %.2f mm2' % (float(np.median(half - hsel[ys, xs])), d, Sn.sum() * MM2))
if a.crop:        # keep only the bounding box of ROI (faster iterations)
    ys, xs = np.nonzero(roi); c0, c1, d0, d1 = max(ys.min() - 8, 0), min(ys.max() + 9, H), max(xs.min() - 8, 0), min(xs.max() + 9, W)
    Pn = Pn[:, c0:c1, d0:d1]; Sn = Sn[c0:c1, d0:d1]; roi = roi[c0:c1, d0:d1]; win = np.array([win[0] + c0, win[0] + c1, win[2] + d0, win[2] + d1]); H, W = Sn.shape
np.savez(a.out, P=Pn, S=Sn, cls=np.zeros((H, W), np.uint8), it=np.zeros((H, W), np.int16), win=win, roi=roi, sgn=sgn, n=0)
print('patch state', a.out, 'known mm2 %.2f' % (Sn.sum() * MM2), 'roi mm2 %.1f' % (roi.sum() * MM2))
