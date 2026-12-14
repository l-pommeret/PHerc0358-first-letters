"""tour.py OUT.jpg : do the exploration surfaces followed from X5b to the LEFT and to the RIGHT meet in 3-D ?  For every pixel of the left surface in a box
(far left, height of row 1), nearest point of the right surface in 3-D (lateral < 3 voxels): signed offset along the normal of the left surface, chart position
of that point on the right surface, and the reading of the right surface carried there.  Panels: left reading | right reading carried on the left chart | offset (white < 2 voxels, blue: right surface above, red: below)."""
from lib import *
import cv2, json
from scipy.spatial import cKDTree
O = '/workdir/pommeret/ink0306/prix_out/fable0358_deroule'
L = np.load(O + '/surfaces/states/Lx_explo.npz'); R = np.load(O + '/surfaces/states/Rx_explo.npz'); wl = L['win']; wr = R['win']
mL = np.load(f'{T0}/maps/Lx_rv3_o+00_reverse.npz')['array'].astype(np.float32); mR = np.load(f'{T0}/maps/Rx_rv3_o+00_reverse.npz')['array'].astype(np.float32)
y0, y1, x0, x1 = 500, 1700, -1300, 500; a0, a1, b0, b1 = y0 - wl[0], y1 - wl[0], x0 - wl[2], x1 - wl[2]
PL = L['P'][:, a0:a1, b0:b1]; SL = L['S'][a0:a1, b0:b1]; sg = float(L['sgn'])
Pz = np.where(SL, PL, 0); w = ndi.gaussian_filter(SL.astype(np.float32), 2); Q = np.stack([ndi.gaussian_filter(Pz[c], 2) / np.maximum(w, 1e-6) for c in range(3)])
dy = np.stack([np.gradient(Q[c], axis=0) for c in range(3)]); dx = np.stack([np.gradient(Q[c], axis=1) for c in range(3)]); N = np.cross(dy, dx, axis=0); N /= np.linalg.norm(N, axis=0, keepdims=True) + 1e-9; N *= sg
SR = R['S'] & (R['it'] > 0); yr, xr = np.nonzero(SR[::2, ::2]); rp = R['P'][:, ::2, ::2][:, yr, xr].T.astype(np.float32); tree = cKDTree(rp)
yl, xl = np.nonzero(SL); q = PL[:, yl, xl].T.astype(np.float32); d, i = tree.query(q, k=1, distance_upper_bound=40.0, workers=8); ok = np.isfinite(d)
v = q[ok] - rp[i[ok]]; n = N[:, yl[ok], xl[ok]].T; dn = -np.sum(v * n, axis=1); lat = np.sqrt(np.maximum(np.sum(v * v, axis=1) - dn * dn, 0)); f = lat < 3
H, W = SL.shape; off = np.full((H, W), np.nan, np.float32); car = np.full((H, W), np.nan, np.float32); ry = np.full((H, W), np.nan, np.float32); rx = np.full((H, W), np.nan, np.float32)
yy, xx = yl[ok][f], xl[ok][f]; off[yy, xx] = dn[f]; car[yy, xx] = mR[yr[i[ok][f]] * 2, xr[i[ok][f]] * 2]; ry[yy, xx] = yr[i[ok][f]] * 2 + wr[0]; rx[yy, xx] = xr[i[ok][f]] * 2 + wr[2]
m = np.isfinite(off); res = dict(left_box_chart=[y0, y1, x0, x1], facing_mm2=float(m.sum() * MM2), offset_median=float(np.nanmedian(off)), within2=float((np.abs(off[m]) < 2).mean()), within6=float((np.abs(off[m]) < 6).mean()),
           chart_shift_x_median_px=float(np.nanmedian(rx[m] - (xx + x0))), chart_shift_x_q25_q75=[float(t) for t in np.nanpercentile(rx[m] - (xx + x0), [25, 75])], chart_shift_y_median_px=float(np.nanmedian(ry[m] - (yy + y0))), right_chart_x_range=[float(np.nanmin(rx)), float(np.nanmax(rx))], right_chart_y_range=[float(np.nanmin(ry)), float(np.nanmax(ry))])
same = m & (np.abs(off) < 2); A = mL[a0:a1, b0:b1]
if same.sum() > 500: res['corr_left_reading_vs_right_reading_where_same_face'] = float(np.corrcoef(A[same & np.isfinite(A) & np.isfinite(car)], car[same & np.isfinite(A) & np.isfinite(car)])[0, 1]); res['same_face_mm2'] = float(same.sum() * MM2)
mm = m & np.isfinite(A) & np.isfinite(car); res['corr_all_facing'] = float(np.corrcoef(A[mm], car[mm])[0, 1])
print(json.dumps(res)); json.dump(res, open(O + '/private/left_and_right_explorations_meet.json', 'w'), indent=1)
def tone(a): t = (255 * (1 - np.clip((np.nan_to_num(a, nan=0.2) - 0.2) / 0.5, 0, 1))).astype(np.uint8); r = np.stack([t, t, t], -1); r[~np.isfinite(a)] = (226, 214, 206); return r
c = np.clip(off / 25, -1, 1); col = np.full((H, W, 3), (226, 214, 206), np.uint8); cc = np.zeros((H, W, 3), np.float32); cc[..., 0] = np.where(c > 0, 255, 255 * (1 + c)); cc[..., 2] = np.where(c < 0, 255, 255 * (1 - c)); cc[..., 1] = 255 * (1 - np.abs(c)); col[m] = cc[m].astype(np.uint8)
gap = np.full((H, 12, 3), 255, np.uint8); cv2.imwrite(sys.argv[1], np.hstack([tone(np.where(SL, A, np.nan)), gap, tone(car), gap, col])[::2, ::2], [cv2.IMWRITE_JPEG_QUALITY, 88])
