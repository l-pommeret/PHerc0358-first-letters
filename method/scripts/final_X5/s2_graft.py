"""s2_graft.py [PATCH=patch.npz] [OUT=X5s] : graft the hinge model of s1_patch.py into the chart of X3, where X3 has no mesh (the removed plate) or does not follow the sheet.
R (pixels to replace) = the plate removed from the final X3 mesh + small holes of the zone nearby + X3 pixels further than 3 voxels from the measured faces of the model, dilated 10 px.
Placement: nodes of the model (step 4 in c and s, true 3-D triangles) ; nodes that coincide in 3-D (< 1.2 voxel) with X3 pixels kept outside R are fixed on the chart
coordinates of those pixels ; the others are placed by the discrete harmonic map (cotangent weights) with these fixed nodes as boundary values.  Then each pixel of R gets
its model coordinates (c, s) by linear interpolation in the placed triangles, hence its 3-D position.  No ink information."""
import sys, numpy as np, cv2, time
sys.dont_write_bytecode = True
from scipy import ndimage as ndi, sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.interpolate import LinearNDInterpolator
PO = '/workdir/pommeret/ink0306/prix_out/'; K = '/dev/shm/pommeret_fable0358_x5/keep/'; PATCH = sys.argv[1] if len(sys.argv) > 1 else 'patch.npz'; OUT = sys.argv[2] if len(sys.argv) > 2 else 'X5s'; t0 = time.time(); MM = 9.362e-3 ** 2
f = np.load(PO + 'fable0358_avantbeta/keep/FV_frame.npz'); o, tr, tc, n = [f[k].astype(np.float64) for k in ('o', 'tr', 'tc', 'n')]
p = np.load(K + PATCH); PA, PB, LB = p['PA'].astype(np.float64), p['PB'].astype(np.float64), p['LB']; CLO, CHI, SFL, SRI = map(int, p['box']); nc, ns = PA.shape
cc = np.arange(CLO, CHI, dtype=np.float64)[:, None]; X = o[:, None, None] + cc[None] * tc[:, None, None] + PA[None] * tr[:, None, None] + PB[None] * n[:, None, None]          # zyx (3, nc, ns)
Q = np.load(K + 'X3_Q.npy'); L3 = np.load(K + 'X3_lab.npz'); valid = L3['valid']; mv = np.load(K + 'X3_meshvalid.npy'); zone = np.load(K + 'X3_zone.npy'); H, W = valid.shape
Y0, Y1, X0, X1 = 1350, 2900, 1350, 2950; win = (slice(Y0, Y1), slice(X0, X1)); v = valid[win]; m = mv[win]; q = Q[(slice(None),) + win]; hh, ww = v.shape
# ---- distance of the X3 pixels to the model, and model label / coordinates of the nearest model point
tree = cKDTree(X.reshape(3, -1).T); ys, xs = np.nonzero(v); d, j = tree.query(q[:, ys, xs].T, distance_upper_bound=80, workers=8); D = np.full(v.shape, np.inf, np.float32); D[ys, xs] = d
jl = np.where(np.isfinite(d), j, 0); NL = np.zeros(v.shape, np.uint8); NL[ys, xs] = LB.ravel()[jl]; NC = np.full(v.shape, -9999, np.int32); NS = np.full(v.shape, -9999, np.int32); NC[ys, xs] = jl // ns; NS[ys, xs] = jl % ns
inter = np.isfinite(D) & (NC > 8) & (NC < nc - 9) & (NS > 8) & (NS < ns - 9)                       # nearest model point not on the rim of the model
# ---- R
hole = v & ~m; lab, nl = ndi.label(hole); plate = lab == lab[2000 - Y0, 2250 - X0]; assert plate[2000 - Y0, 2250 - X0]; print('plate removed from the X3 mesh: %.2f mm2' % (plate.sum() * MM))
wrong = m & inter & (D > 3.0) & (NL == 3) & (ndi.distance_transform_edt(~plate) < 120); wrong = ndi.binary_opening(wrong, iterations=2)
nomesh = ~m; lab2, n2 = ndi.label(nomesh & zone[win]); small = np.zeros(v.shape, bool)
for i, sl in enumerate(ndi.find_objects(lab2)):
    comp = lab2[sl] == i + 1; a_ = comp.sum() * MM
    if a_ < 2.0 and not (comp & plate[sl]).any(): small[sl] |= comp
core = plate | wrong | small; R = ndi.binary_dilation(core, iterations=10)
print('X3 mesh pixels > 3 voxels from the measured faces of the model near the plate: %.2f mm2 ; small holes of the zone: %.2f mm2 ; R: %.2f mm2' % (wrong.sum() * MM, small.sum() * MM, R.sum() * MM))
# ---- nodes of the model, ties to X3 outside R
st = 4; ci = np.arange(0, nc, st); si = np.arange(0, ns, st); G = X[:, ci][:, :, si]; gh, gw = len(ci), len(si); P3 = G.reshape(3, -1).T; N = len(P3)
keepx = m & ~ndi.binary_dilation(core, iterations=2); ky, kx = np.nonzero(keepx); tx = cKDTree(q[:, ky, kx].T); dd, jj = tx.query(P3, k=4, distance_upper_bound=3.0, workers=8)
wgt = np.where(np.isfinite(dd), 1.0 / (dd ** 2 + 0.05), 0.0); jj = np.where(np.isfinite(dd), jj, 0); tied = dd[:, 0] < 1.2
# normals: a tie is kept only between faces turned the same way (at the pinched bottom of the fold the two limbs lie within a voxel of each other)
wq = ndi.gaussian_filter(v.astype(np.float32), 2.0); qsm = np.stack([ndi.gaussian_filter(np.where(v, q[i], 0), 2.0) / np.maximum(wq, 1e-4) for i in range(3)]); N3 = np.cross(np.gradient(qsm, axis=2), np.gradient(qsm, axis=1), axis=0); N3 /= np.maximum(np.linalg.norm(N3, axis=0), 1e-9)
NM = np.cross(np.gradient(X, axis=2), np.gradient(X, axis=1), axis=0); NM /= np.maximum(np.linalg.norm(NM, axis=0), 1e-9); nm = NM[:, ci][:, :, si].reshape(3, -1).T; dotn = (nm * N3[:, ky[jj[:, 0]], kx[jj[:, 0]]].T).sum(1); sg_ = np.sign(np.median(dotn[tied]))
print('normal agreement of the ties: sign %+.0f ; ties with opposite or oblique faces dropped: %d' % (sg_, int((tied & (dotn * sg_ < 0.6)).sum()))); tied &= dotn * sg_ >= 0.6
tu = (wgt * (kx[jj] + X0)).sum(1) / np.maximum(wgt.sum(1), 1e-9); tv = (wgt * (ky[jj] + Y0)).sum(1) / np.maximum(wgt.sum(1), 1e-9)
# consistency of the ties: a tied node must have tied neighbours at about the right chart distance (drops stray matches on another fold of the chart)
idx = np.arange(N).reshape(gh, gw); T = np.concatenate([np.stack([idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel()], 1), np.stack([idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()], 1)])
tug = np.where(tied, tu, np.nan).reshape(gh, gw); tvg = np.where(tied, tv, np.nan).reshape(gh, gw); bad = np.zeros((gh, gw), bool)
for ax in (0, 1):
    du = np.diff(tug, axis=ax); dv = np.diff(tvg, axis=ax); l2 = np.hypot(du, dv); l3 = np.linalg.norm(np.diff(G, axis=ax + 1), axis=0); b_ = np.isfinite(l2) & (np.abs(l2 - l3) > 0.5 * l3 + 2)
    if ax == 0: bad[:-1] |= b_; bad[1:] |= b_
    else: bad[:, :-1] |= b_; bad[:, 1:] |= b_
tied &= ~ndi.binary_dilation(bad, iterations=1).ravel(); print('model nodes %d ; tied to X3 %d ; ties dropped as inconsistent %d' % (N, tied.sum(), bad.sum()), flush=True)
# ---- cotangent Laplacian on the 3-D triangles, harmonic placement of the free nodes
P1, P2, P3_ = P3[T[:, 0]], P3[T[:, 1]], P3[T[:, 2]]
def cot(a_, b_): cr = np.linalg.norm(np.cross(a_, b_), axis=1); return np.clip((a_ * b_).sum(1) / np.maximum(cr, 1e-9), -3, 20)
Wt = np.stack([0.5 * cot(P1 - P3_, P2 - P3_), 0.5 * cot(P2 - P1, P3_ - P1), 0.5 * cot(P3_ - P2, P1 - P2)], 1); Wt = np.maximum(Wt, 1e-3)            # weights of edges (0,1), (1,2), (2,0)
I = []; J = []; Vv = []
for k in range(3):
    i_, j_ = T[:, k], T[:, (k + 1) % 3]; w_ = Wt[:, k]; I += [i_, j_, i_, j_]; J += [i_, j_, j_, i_]; Vv += [w_, w_, -w_, -w_]
Lap = sp.csr_matrix((np.concatenate(Vv), (np.concatenate(I), np.concatenate(J))), shape=(N, N)); free = ~tied; Lff = Lap[free][:, free].tocsc() + 1e-9 * sp.eye(int(free.sum()), format='csc'); Lfc = Lap[free][:, tied]
lu = splu(Lff); u = np.zeros(N); vv_ = np.zeros(N); u[tied] = tu[tied]; vv_[tied] = tv[tied]; u[free] = lu.solve(-(Lfc @ tu[tied])); vv_[free] = lu.solve(-(Lfc @ tv[tied]))
uv = np.stack([u, vv_], 1); e1 = uv[T[:, 1]] - uv[T[:, 0]]; e2 = uv[T[:, 2]] - uv[T[:, 0]]; ar = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; a3 = 0.5 * np.linalg.norm(np.cross(P2 - P1, P3_ - P1), axis=1)
cen = uv[T].mean(1); inR = R[np.clip(np.round(cen[:, 1]).astype(int) - Y0, 0, hh - 1), np.clip(np.round(cen[:, 0]).astype(int) - X0, 0, ww - 1)] & (cen[:, 0] > X0) & (cen[:, 0] < X1) & (cen[:, 1] > Y0) & (cen[:, 1] < Y1)
sgn = np.sign(np.median(ar[inR])); ratio = np.abs(ar[inR]) / 2 / a3[inR]
print('triangles whose centre falls in R: %d ; flipped %d ; chart area / 3-D area pct 1/5/50/95/99 %s ; 3-D area of these triangles %.2f mm2 for %.2f mm2 of chart' % (inR.sum(), (ar[inR] * sgn <= 0).sum(), np.percentile(ratio, [1, 5, 50, 95, 99]).round(3), a3[inR].sum() * MM, R.sum() * MM), flush=True)
fl_ = np.nonzero(inR & (ar * sgn <= 0))[0]; print('flipped triangles: chart (x, y) and model (c, s):', [(int(cen[k_, 0]), int(cen[k_, 1]), int((T[k_, 0] // gw) * st + CLO), int((T[k_, 0] % gw) * st - SFL)) for k_ in fl_[:20]])
# ---- raster of R: only the triangles that reach R (so that a far part of the model can never be drawn here), orientation checked
sel = np.nonzero(ndi.binary_dilation(R, iterations=6)[np.clip(np.round(cen[:, 1]).astype(int) - Y0, 0, hh - 1), np.clip(np.round(cen[:, 0]).astype(int) - X0, 0, ww - 1)] & (ar * sgn > 0) & (cen[:, 0] > X0) & (cen[:, 0] < X1) & (cen[:, 1] > Y0) & (cen[:, 1] < Y1))[0]
# triangle-index image (each placed triangle drawn with its own number), then barycentric interpolation of the model coordinates inside each triangle
tid = np.full((hh, ww), -1, np.int32)
for k_ in sel: cv2.fillConvexPoly(tid, np.round((uv[T[k_]] - np.array([X0, Y0])) * 16).astype(np.int32), int(k_), shift=4)
cov = tid >= 0; ry, rx = np.nonzero(R & cov); tt = T[tid[ry, rx]]; pa = uv[tt[:, 0]] - np.array([X0, Y0]); pb = uv[tt[:, 1]] - np.array([X0, Y0]); pc = uv[tt[:, 2]] - np.array([X0, Y0]); pp = np.stack([rx, ry], 1).astype(np.float64)
d00 = pb - pa; d01 = pc - pa; d02 = pp - pa; den = d00[:, 0] * d01[:, 1] - d00[:, 1] * d01[:, 0]; l1 = (d02[:, 0] * d01[:, 1] - d02[:, 1] * d01[:, 0]) / den; l2 = (d00[:, 0] * d02[:, 1] - d00[:, 1] * d02[:, 0]) / den; l0 = 1 - l1 - l2
lam = np.clip(np.stack([l0, l1, l2], 1), -0.2, 1.2); lam /= lam.sum(1, keepdims=True); gcn = (tt // gw) * float(st); gsn = (tt % gw) * float(st); g = np.stack([(lam * gcn).sum(1), (lam * gsn).sum(1)], 1); okg = np.isfinite(g).all(1)
print('R pixels covered by the placed model: %.4f' % ((cov & R).sum() / max(R.sum(), 1)))
gc = np.full((hh, ww), np.nan, np.float32); gs = np.full((hh, ww), np.nan, np.float32); gc[ry[okg], rx[okg]] = g[okg, 0]; gs[ry[okg], rx[okg]] = g[okg, 1]; Rk = np.isfinite(gc)
Qp = np.stack([ndi.map_coordinates(X[i], [np.nan_to_num(gc), np.nan_to_num(gs)], order=1, mode='nearest') for i in range(3)]).astype(np.float32)
lp = LB[np.clip(np.round(np.nan_to_num(gc)).astype(int), 0, nc - 1), np.clip(np.round(np.nan_to_num(gs)).astype(int), 0, ns - 1)]
# ---- blend on the outer ring of R (there X3 is kept and agrees with the model), write the new source geometry on the X3 canvas
ring = np.clip(ndi.distance_transform_edt(Rk) / 8.0, 0, 1).astype(np.float32); good3 = m & (D < 3.0); wgt_ = np.where(Rk, np.where(good3, ring, 1.0), 0.0).astype(np.float32)
dj = np.linalg.norm(Qp - q, axis=0); print('step between model and X3 on the ring of R (X3 kept, < 3 voxels): median %.2f p90 %.2f p99 %.2f voxels' % tuple(np.percentile(dj[Rk & good3 & (ring < 1)], [50, 90, 99])))
big_ = Rk & good3 & (ring < 1) & (dj > 5); lb_, nb_ = ndi.label(ndi.binary_dilation(big_, iterations=3)); print('ring pixels with a step > 5 voxels: %d in %d places:' % (big_.sum(), nb_), [(int(sl[1].start + X0), int(sl[0].start + Y0), int(sl[1].stop - sl[1].start), int(sl[0].stop - sl[0].start)) for sl in ndi.find_objects(lb_)][:15])
qn = q * (1 - wgt_) + Qp * wgt_; Qn = Q.copy(); Qn[(slice(None),) + win] = np.where(Rk[None], qn, q)
validn = valid.copy(); validn[win] |= Rk; sup = L3['support'].copy(); sup[win] = np.where(Rk & (wgt_ >= 1), np.isin(lp, (1, 3)), sup[win] & (v | Rk))
src = L3['src'].copy(); src[win] = np.where(Rk, np.where(gs >= SFL, 2, 1), src[win]); kind = L3['kind'].copy(); kind[win] = np.where(Rk, 0, kind[win])
graft = np.zeros((H, W), bool); graft[win] = Rk; plate_f = np.zeros((H, W), bool); plate_f[win] = plate; GC = np.full((H, W), np.nan, np.float32); GS = GC.copy(); GC[win] = gc + CLO; GS[win] = gs - SFL; glab = np.zeros((H, W), np.uint8); glab[win] = np.where(Rk, lp, 0)
np.savez_compressed(K + OUT + '_geom.npz', Q=Qn, valid=validn, support=sup, src=src, kind=kind, graft=graft, plate=plate_f, graft_c=GC, graft_s=GS, graft_label=glab, graft_weight=np.pad(wgt_, ((Y0, H - Y1), (X0, W - X1))))
print('new source geometry: valid %.2f mm2 (X3 %.2f) ; grafted %.2f mm2, of which measured faces %.2f mm2, flank %.2f mm2 ; labels in the graft %s' % (validn.sum() * MM, valid.sum() * MM, Rk.sum() * MM, (Rk & np.isin(lp, (1, 3))).sum() * MM, (Rk & (gs >= SFL)).sum() * MM, {int(a_): int(b_) for a_, b_ in zip(*np.unique(lp[Rk], return_counts=True))}))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 4, figsize=(36, 9)); ext = (X0, X1, Y1, Y0)
ax[0].imshow(np.where(np.isfinite(D), np.clip(D, 0, 10), np.nan), cmap='turbo', extent=ext); ax[0].contour(np.arange(X0, X1), np.arange(Y0, Y1), R, [0.5], colors='w', linewidths=0.6); ax[0].set_title('distance X3 -> model (voxels, clipped at 10) ; white: R')
ax[1].imshow(m.astype(int) + v + 2 * Rk, cmap='viridis', extent=ext); tn = np.nonzero(tied)[0][::7]; ax[1].plot(tu[tn], tv[tn], '.', ms=0.5, color='r'); ax[1].set_title('X3 mesh / geometry / graft ; red: tied model nodes')
ax[2].imshow(np.where(Rk, lp, np.nan), cmap='tab10', vmin=0, vmax=9, extent=ext); ax[2].set_title('label of the graft (0 arc, 1/2 floor measured/not, 3/4/5 flank air/joint/filled)')
fr = np.nonzero(free)[0]; ax[3].imshow(Rk, cmap='gray', extent=ext, alpha=0.4); ax[3].plot(u[fr], vv_[fr], '.', ms=0.6, color='b'); ax[3].set_xlim(X0, X1); ax[3].set_ylim(Y1, Y0); ax[3].set_title('free model nodes after harmonic placement')
for x in ax: x.set_xlim(1650, 2750); x.set_ylim(2650, 1600)
plt.tight_layout(); plt.savefig('/dev/shm/pommeret_fable0358_x5/view/s2_graft_%s.png' % OUT, dpi=60); print('GRAFT_DONE %.0fs' % (time.time() - t0))
