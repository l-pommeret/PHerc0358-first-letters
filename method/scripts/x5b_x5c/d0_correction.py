"""d0_correction.py : the corrected surface, pixel by pixel, in the chart of X5 (no ink input; CT geometry only).
 1. extended chart = X5 + the bay left of sign 6 (membrane of e0_bay.py), where the face followed from X5 reaches it (e1_baytrack.py, tolerance 0.7), holes closed (3 px), strips thinner than 12 px removed, pinholes of at most 150 px closed ;
 2. delta = depth of the face followed from the 12 signs (keep/DEV_100.npz ; in the bay: keep/E_track.npz) relative to the chart, completed (linear), median 9 px, Gaussian 5 px ;
 3. for each block to correct (ids given on the command line: indices in private/deviation_blocks_100.json): block = connected part of (sign * delta > 3) that overlaps the
    block of the list most, limited to 15 px around that block (the part that passed the tests), closed (5 px) ; weight w = Gaussian (4 px) of the block dilated by 6 px, times the smooth step of |delta| (0 below 2, 1 above 4) ; in the bay w = 1 ;
 4. corrected surface P' = P - w * delta * Nd (Nd = chart normal smoothed over 8 px).  Outside the blocks and the bay the surface is X5 exactly.
-> keep/COR.npz : P (float32, whole canvas), N, valid, hs, w, block labels, bay mask, x5valid."""
import sys, json, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
from scipy.interpolate import griddata, NearestNDInterpolator
ids = [int(a) for a in sys.argv[1:]]; blocks = json.load(open('private/deviation_blocks_100.json')); MM2 = 9.362e-3 ** 2
g = np.load('keep/A_chart.npz'); P = g['P'].astype(np.float32); N = g['N'].astype(np.float32); valid = g['valid'].copy(); H, W = valid.shape; x5valid = valid.copy()
D = np.load('keep/DEV_100.npz'); hc = D['hc'].astype(np.float32); lab = D['lab']
# ---- 1. the bay
E = np.load('keep/E_chart.npz'); ET = np.load('keep/E_track.npz'); Y0, Y1, X0, X1 = E['win']; fill = E['fill']; hb = ET['h07']
ok = fill & np.isfinite(hb); okc = ndi.binary_closing(ok | E['x5valid'], iterations=3) & fill; l2, n2 = ndi.label(okc | E['x5valid']); main = l2 == np.bincount(l2[E['x5valid']]).argmax(); bay = okc & main
bay = ndi.binary_opening(bay | E['x5valid'], iterations=6) & fill          # no strips thinner than 12 px
hl, hn = ndi.label(~(bay | E['x5valid'])); hsz = ndi.sum(np.ones_like(hl), hl, range(1, hn + 1)); small_h = np.isin(hl, [i + 1 for i in range(hn) if hsz[i] <= 150]) & fill; bay |= small_h      # pinholes of at most 150 px closed
l4, n4 = ndi.label(bay | E['x5valid']); bay &= (l4 == np.bincount(l4[E['x5valid']]).argmax())
print('bay: followed face on %.2f mm2 ; added to the surface %.2f mm2 (zone part: see the zone audit)' % (ok.sum() * MM2, bay.sum() * MM2))
bayf = np.zeros((H, W), bool); bayf[Y0:Y1, X0:X1] = bay
P[:, Y0:Y1, X0:X1] = np.where(bay[None], E['P'], P[:, Y0:Y1, X0:X1]); N[:, Y0:Y1, X0:X1] = np.where(bay[None], E['N'], N[:, Y0:Y1, X0:X1]); valid |= bayf
hcE = hc.copy(); sub = hcE[Y0:Y1, X0:X1]; sub[bay] = hb[bay]
# ---- 2-3. delta, blocks, weights
hs = np.zeros((H, W), np.float32); wt = np.zeros((H, W), np.float32); blab = np.zeros((H, W), np.uint8); info = []
for n_, bi in enumerate(ids):
    b = blocks[bi]; sgn = 1.0 if b['h_q10_50_90'][1] > 0 else -1.0
    a0, a1, c0, c1 = max(0, b['y0'] - 220), min(H, b['y1'] + 220), max(0, b['x0'] - 220), min(W, b['x1'] + 220)
    if n_ == 0: a0, a1, c0, c1 = min(a0, Y0), max(a1, Y1), min(c0, X0), max(c1, X1)       # the first block (sign 6) includes the bay window
    h = hcE[a0:a1, c0:c1]; v = valid[a0:a1, c0:c1]; okh = np.isfinite(h) & v; ii, jj = np.nonzero(okh); st = max(1, len(ii) // 150000); G = np.mgrid[0:h.shape[0], 0:h.shape[1]]
    hf = griddata(np.c_[ii[::st], jj[::st]], h[okh][::st], (G[0], G[1]), method='linear'); m = ~np.isfinite(hf)
    if m.any(): hf[m] = NearestNDInterpolator(np.c_[ii[::st], jj[::st]], h[okh][::st])(*np.nonzero(m))
    hf[okh] = h[okh]; delta = ndi.gaussian_filter(ndi.median_filter(hf.astype(np.float32), 9), 5.0)
    l3, n3 = ndi.label((sgn * delta > 3.0) & v); ov = np.bincount(l3[(lab[a0:a1, c0:c1] == lab[b['y0']:b['y1'], b['x0']:b['x1']].max()) & (l3 > 0)].ravel()) if False else None
    target = lab[a0:a1, c0:c1]; tid = np.bincount(lab[b['y0']:b['y1'], b['x0']:b['x1']][lab[b['y0']:b['y1'], b['x0']:b['x1']] > 0]).argmax(); cnt = np.bincount(l3[(target == tid) & (l3 > 0)], minlength=n3 + 1); k = int(cnt.argmax()); assert cnt[k] > 0
    block = ndi.binary_closing((l3 == k) & ndi.binary_dilation(target == tid, iterations=15), iterations=5) & v      # never further than 15 px from the block that passed the tests
    bw = bayf[a0:a1, c0:c1]
    w = ndi.gaussian_filter(ndi.binary_dilation(block, iterations=6).astype(np.float32), 4.0) * np.clip((np.abs(delta) - 2.0) / 2.0, 0, 1)
    if bw.any(): w = np.maximum(w, np.where(bw, 1.0, 0.0)); w = np.where(bw, 1.0, w)
    w[~v] = 0; cur = (w * delta).astype(np.float32)
    if bw.any():                                           # soften the junction between the bay (w = 1) and the X5 pixels outside the block (2-px Gaussian on a 6-px band around the bay edge)
        band = ndi.binary_dilation(bw, iterations=6) & ndi.binary_dilation(~bw & v, iterations=6) & v; sm = ndi.gaussian_filter(np.where(v, cur, 0), 2.0) / np.maximum(ndi.gaussian_filter(v.astype(np.float32), 2.0), 1e-3); cur = np.where(band & ~bw, np.where(np.abs(cur) > 0.01, sm, cur), cur); cur = np.where(band & bw, sm, cur)
    sel = np.abs(cur) > np.abs(hs[a0:a1, c0:c1]); hs[a0:a1, c0:c1] = np.where(sel, cur, hs[a0:a1, c0:c1]); wt[a0:a1, c0:c1] = np.maximum(wt[a0:a1, c0:c1], w); blab[a0:a1, c0:c1][block | bw] = n_ + 1
    core = (w > 0.5) & ~bw; yy, xx = np.nonzero(core); tilt = np.degrees(np.arctan(np.hypot(*np.gradient(cur))))
    d = dict(block=bi, sign=sgn, moved_mm2=round(float(core.sum() * MM2), 2), bbox_y0_y1_x0_x1=[int(yy.min() + a0), int(yy.max() + a0), int(xx.min() + c0), int(xx.max() + c0)], shift_q10_50_90_max=[round(float(x), 1) for x in np.percentile(np.abs(cur[core]), [10, 50, 90, 100])],
             slope_deg_q50_95=[round(float(x), 1) for x in np.percentile(tilt[core], [50, 95])], steeper_than_25deg_mm2=round(float(((tilt > 25) & (w > 0.01)).sum() * MM2), 2), followed_face_reached_in_block=round(float(okh[core].mean()), 2))
    info.append(d); print(json.dumps(d))
hs[~valid] = 0
# ---- 4. corrected positions and normals
idx = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True); ch = ndi.binary_dilation(np.abs(hs) > 1e-3, iterations=30) | ndi.binary_dilation(bayf, iterations=30)
ys, xs = np.nonzero(ch); b0, b1, d0, d1 = max(0, ys.min() - 40), min(H, ys.max() + 40), max(0, xs.min() - 40), min(W, xs.max() + 40); print('working box', b0, b1, d0, d1)
Nf = N[:, idx[0][b0:b1, d0:d1], idx[1][b0:b1, d0:d1]]; Pf = P[:, idx[0][b0:b1, d0:d1], idx[1][b0:b1, d0:d1]].astype(np.float64); vv = valid[b0:b1, d0:d1]; h2 = hs[b0:b1, d0:d1]
Nd = np.stack([ndi.gaussian_filter(Nf[i], 8.0) for i in range(3)]); Nd /= np.linalg.norm(Nd, axis=0, keepdims=True) + 1e-9; P2 = Pf - h2[None] * Nd
Ps = np.stack([ndi.gaussian_filter(P2[i], 3.0) for i in range(3)]); gy = np.gradient(Ps, axis=1); gx = np.gradient(Ps, axis=2); n = np.cross(gx[::-1], gy[::-1], axis=0)[::-1]; n = -n; n /= np.linalg.norm(n, axis=0, keepdims=True) + 1e-9
sg = np.sign((n * Nf).sum(0)); n *= np.where(sg == 0, 1, sg)[None]
ws = ndi.gaussian_filter(ndi.binary_dilation((np.abs(h2) > 1e-3) | bayf[b0:b1, d0:d1], iterations=8).astype(np.float32), 4.0); ws[~ndi.binary_dilation((np.abs(h2) > 1e-3) | bayf[b0:b1, d0:d1], iterations=20)] = 0
nb = (1 - ws)[None] * Nf + ws[None] * n; nb /= np.linalg.norm(nb, axis=0, keepdims=True) + 1e-9
Pn = P.copy(); Nn = N.copy(); m = (ws > 0) | (np.abs(h2) > 0); Pn[:, b0:b1, d0:d1] = np.where((m & vv)[None], P2, P[:, b0:b1, d0:d1]); Nn[:, b0:b1, d0:d1] = np.where((m & vv)[None], nb, N[:, b0:b1, d0:d1])
chg = np.zeros((H, W), bool); chg[b0:b1, d0:d1] = m & vv
print('changed (position or normal) on %.2f mm2 ; position moved by more than 2 voxels on %.2f mm2 ; new surface (bay) %.2f mm2 ; identical to X5 elsewhere: %s' % (chg.sum() * MM2, ((np.abs(hs) > 2) & x5valid).sum() * MM2, bayf.sum() * MM2, bool((Pn[:, x5valid & ~chg] == g['P'][:, x5valid & ~chg]).all())))
np.savez('keep/COR.npz', P=Pn, N=Nn.astype(np.float32), valid=valid, hs=hs, w=wt, blab=blab, bay=bayf, x5valid=x5valid, changed=chg, box=np.array([b0, b1, d0, d1])); json.dump(info, open('private/correction_blocks.json', 'w'), indent=1)
