"""f2x_fibflat.py (f2_fibflat.py of fable0358_flanc2 with two options: --zeroang, --nofib) GEOM.npz LABELS.npz FIBFIELD.npz OUT.npz [--lam 30] [--step 8] [--iters 100] [--cut wide|arcs|none] [--exclude MASK.npy] [--region y0,y1,x0,x1] [--fixw5 1]
Fibre-guided flattening of the joined surface (W5 + flank).  CT only, no ink input.
Nodes: step-px grid of the source chart, 3-D positions Q (zyx) smoothed at 3 px.  Unknowns: new chart coordinates (u, v) of the nodes.
Energy (local/global, as-rigid-as-possible on the true 3-D triangles):
     sum_t A_t |J_t - R_t|^2  +  lam * sum_t A_t w_t (f_t . grad v)^2
J_t: Jacobian of (u, v) in the isometric frame of triangle t ; R_t: closest rotation (local step) ; f_t: unit direction of the horizontal fibres in that frame
(measured in the CT 1-4 voxels under the surface, ink pixels excluded) ; w_t in [0, 1]: reliability of the measurement.
The second term asks v to be constant along each horizontal fibre: fibres become horizontal lines and, the mesh being connected through the measured parts
of the hinge, a fibre keeps the same v on both limbs of the fold.
--cut wide : the interpolated (unmeasured) arcs of the hinge strip below c = 400 (row 4; 25 to 131 px wide) are removed: nothing unmeasured ties the limbs.
--exclude  : pixels left out of the first solve (patches that cannot be flattened: their 3-D geometry is not a clean face, so they must not tie the two limbs
             either).  Stage 2 puts them back: the nodes of stage 1 are held, the excluded nodes are placed by the ARAP term alone (no fibre term).
--fixw5    : W5 beyond x = 2700 px (far from the hinge) is held on its source coordinates: the frame of the earlier studies is kept."""
import sys, argparse, numpy as np, time
sys.dont_write_bytecode = True
from scipy import ndimage as ndi, sparse as sp
from scipy.sparse.linalg import factorized
from scipy.sparse.csgraph import connected_components
ap = argparse.ArgumentParser(); ap.add_argument('geom'); ap.add_argument('labels'); ap.add_argument('fib'); ap.add_argument('out')
ap.add_argument('--lam', type=float, default=30.0); ap.add_argument('--step', type=int, default=8); ap.add_argument('--iters', type=int, default=100)
ap.add_argument('--cut', default='wide'); ap.add_argument('--wmin', type=float, default=0.05); ap.add_argument('--sig', type=float, default=2.0)
ap.add_argument('--wblock', type=float, default=0.0); ap.add_argument('--pinx', type=float, default=2700.0); ap.add_argument('--region', default=''); ap.add_argument('--fixw5', type=float, default=1.0); ap.add_argument('--exclude', default=''); ap.add_argument('--zeroang', action='store_true'); ap.add_argument('--nofib', default=''); a = ap.parse_args(); t0 = time.time()
g = np.load(a.geom); Q = g['Q'].astype(np.float32); valid = g['valid']; lb = np.load(a.labels); src = lb['src']; kind = lb['kind']; st = a.step; H, W = valid.shape
w = ndi.gaussian_filter(valid.astype(np.float32), 3.0); Qs = np.stack([ndi.gaussian_filter(np.where(valid, Q[i], 0), 3.0) / np.maximum(w, 1e-4) for i in range(3)])
V = ndi.binary_erosion(valid, iterations=2)[::st, ::st]; G = Qs[:, ::st, ::st]; srcn = src[::st, ::st]; cutmask = np.zeros(valid.shape, bool)
if a.cut == 'arcs': cutmask = kind == 2
if a.cut == 'wide': cutmask = (kind == 2) & (np.nan_to_num(lb['abc'][2]) > 400)
if cutmask.any(): print('cut rows y %d-%d, %.2f mm2' % (np.nonzero(cutmask.any(1))[0].min(), np.nonzero(cutmask.any(1))[0].max(), cutmask.sum() * 9.362e-3 ** 2))
V &= ~ndi.binary_dilation(cutmask[::st, ::st], iterations=1); cutmask = ndi.binary_dilation(cutmask, iterations=st)
EX = np.zeros(V.shape, bool)
if a.exclude: EX = np.load(a.exclude)[:H, :W][::st, ::st] & V
idx = -np.ones(V.shape, np.int64); idx[V] = np.arange(V.sum()); N = int(V.sum()); ny, nx = np.nonzero(V); X = G[:, ny, nx].T.astype(np.float64); cx = nx * float(st); cy = ny * float(st); exn = EX[ny, nx]
A_, B_, C_, D_ = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]; ok = (A_ >= 0) & (B_ >= 0) & (C_ >= 0) & (D_ >= 0)
T = np.concatenate([np.stack([A_[ok], B_[ok], C_[ok]], 1), np.stack([B_[ok], D_[ok], C_[ok]], 1)])
P1, P2, P3 = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]; e12 = P2 - P1; e13 = P3 - P1; L = np.linalg.norm(e12, axis=1); ex = e12 / np.maximum(L, 1e-9)[:, None]
x3 = (e13 * ex).sum(1); y3 = np.linalg.norm(e13 - x3[:, None] * ex, axis=1); area = 0.5 * L * y3; good = (area > 1e-2) & np.isfinite(area)
T = T[good]; L = L[good]; x3 = x3[good]; y3 = y3[good]; area = area[good]; nt = len(T)
xs_ = np.stack([np.zeros(nt), L, x3], 1); ys_ = np.stack([np.zeros(nt), np.zeros(nt), y3], 1)
Wc = np.stack([ys_[:, 1] - ys_[:, 2], ys_[:, 2] - ys_[:, 0], ys_[:, 0] - ys_[:, 1]], 1) / (2 * area[:, None]); Zc = np.stack([xs_[:, 2] - xs_[:, 1], xs_[:, 0] - xs_[:, 2], xs_[:, 1] - xs_[:, 0]], 1) / (2 * area[:, None])
ri = np.repeat(np.arange(nt), 3); Dx = sp.csr_matrix((Wc.ravel(), (ri, T.ravel())), shape=(nt, N)); Dy = sp.csr_matrix((Zc.ravel(), (ri, T.ravel())), shape=(nt, N))
def main_comp(Tsel):
    Ad = sp.coo_matrix((np.ones(len(Tsel) * 3), (np.r_[Tsel[:, 0], Tsel[:, 1], Tsel[:, 2]], np.r_[Tsel[:, 1], Tsel[:, 2], Tsel[:, 0]])), shape=(N, N)); nc, lab = connected_components(Ad, directed=False)
    used = np.zeros(N, bool); used[Tsel.ravel()] = True; cnt = np.bincount(lab[used], minlength=nc); return (lab == cnt.argmax()) & used
t1 = ~exn[T].any(1); k1 = main_comp(T[t1]); t1 &= k1[T].all(1); k2 = main_comp(T); t2 = k2[T].all(1)
print('nodes %d ; stage 1 (trusted) nodes %d triangles %d ; stage 2 (all) nodes %d triangles %d' % (N, k1.sum(), t1.sum(), k2.sum(), t2.sum()), flush=True)
# ---- fibre direction per triangle: chart angle (smoothed field) -> local isometric frame
f = np.load(a.fib); ang = f['angle'].copy(); ang = np.where(np.isfinite(ang), 0.0, np.nan) if a.zeroang else ang  # --zeroang: the source chart already has straight fibres (X3): its rows are the fibres
wt = f['weight'].copy(); fy = f['ys'].astype(np.float64); fx = f['xs'].astype(np.float64); okf = np.isfinite(ang) & (wt > a.wblock)
# robust preparation of the block field: blocks further than 6 deg from the median of their 5 x 5 neighbourhood are dropped (crumpled places, scale edges)
A0 = np.where(okf, ang, np.nan); med = ndi.generic_filter(A0, np.nanmedian, size=5, mode='nearest'); bad = okf & (np.abs(A0 - med) > 6.0); okf &= ~bad; print('fibre blocks used %d, dropped as outliers %d' % (okf.sum(), bad.sum()))
wn = np.where(okf, wt, 0); c2 = ndi.gaussian_filter(wn * np.cos(2 * np.radians(np.nan_to_num(ang))), a.sig); s2 = ndi.gaussian_filter(wn * np.sin(2 * np.radians(np.nan_to_num(ang))), a.sig); wsm = ndi.gaussian_filter(wn, a.sig)
angs = np.degrees(np.arctan2(s2, c2)) / 2; cohs = np.hypot(c2, s2) / np.maximum(wsm, 1e-9)
tcx = cx[T].mean(1); tcy = cy[T].mean(1); gi = (tcy - fy[0]) / (fy[1] - fy[0]); gj = (tcx - fx[0]) / (fx[1] - fx[0])
th = np.radians(ndi.map_coordinates(angs, [gi, gj], order=1, mode='nearest')); wq = ndi.map_coordinates(wsm * cohs, [gi, gj], order=1, mode='nearest')
wref = np.percentile(wq[wq > 0], 60); wtri = np.clip(wq / wref, 0, 1); wtri[wtri < a.wmin] = 0; wtri[~t1] = 0
if a.region:
    ry0, ry1, rx0, rx1 = map(float, a.region.split(',')); wtri[(tcy < ry0) | (tcy >= ry1) | (tcx < rx0) | (tcx >= rx1)] = 0
if a.nofib:
    nf_ = np.load(a.nofib); wtri[nf_[np.clip(np.round(tcy).astype(int), 0, H - 1), np.clip(np.round(tcx).astype(int), 0, W - 1)]] = 0; print('fibre term switched off on %d triangles (--nofib)' % int(nf_[np.clip(np.round(tcy).astype(int), 0, H - 1), np.clip(np.round(tcx).astype(int), 0, W - 1)].sum()))
c12 = np.stack([cx[T[:, 1]] - cx[T[:, 0]], cy[T[:, 1]] - cy[T[:, 0]]], 1); c13 = np.stack([cx[T[:, 2]] - cx[T[:, 0]], cy[T[:, 2]] - cy[T[:, 0]]], 1)
det = c12[:, 0] * c13[:, 1] - c12[:, 1] * c13[:, 0]; i11 = c13[:, 1] / det; i12 = -c13[:, 0] / det; i21 = -c12[:, 1] / det; i22 = c12[:, 0] / det
m11 = L * i11 + x3 * i21; m12 = L * i12 + x3 * i22; m21 = y3 * i21; m22 = y3 * i22
fxl = m11 * np.cos(th) + m12 * np.sin(th); fyl = m21 * np.cos(th) + m22 * np.sin(th); nrm = np.hypot(fxl, fyl); fxl /= nrm; fyl /= nrm
Ff = sp.diags(fxl) @ Dx + sp.diags(fyl) @ Dy
print('triangles with a fibre weight: %.1f %% of stage 1 ; chart angle there pct 5/25/50/75/95 %s' % (100 * (wtri[t1] > 0).mean(), np.percentile(np.degrees(th[wtri > 0]), [5, 25, 50, 75, 95]).round(2)), flush=True)
eps = 1e-7 * area.mean(); far = (srcn[ny, nx] == 1) & (cx > a.pinx); u = cx.copy(); v = cy.copy()
def stats(tag, tsel):
    j11 = Dx @ u; j12 = Dy @ u; j21 = Dx @ v; j22 = Dy @ v; dt = j11 * j22 - j12 * j21; fro2 = j11 ** 2 + j12 ** 2 + j21 ** 2 + j22 ** 2
    s1 = np.sqrt(np.maximum((fro2 + np.sqrt(np.maximum(fro2 ** 2 - 4 * dt ** 2, 0))) / 2, 0)); s2_ = np.abs(dt) / np.maximum(s1, 1e-9)
    fa = np.degrees(np.arctan2(j21 * fxl + j22 * fyl, j11 * fxl + j12 * fyl)); m = (wtri > 0) & tsel
    print('%s: flipped %.5f | sigma_max pct 50/95/99 %s sigma_min pct 1/5/50 %s | beyond 10%% %.4f beyond 20%% %.4f | fibre angle (weighted tris) pct 5/25/50/75/95 %s' % (
        tag, float((dt[tsel] <= 0).mean()), np.percentile(s1[tsel], [50, 95, 99]).round(3), np.percentile(s2_[tsel], [1, 5, 50]).round(3), float(((s1 > 1.1) | (s2_ < 0.9))[tsel].mean()), float(((s1 > 1.2) | (s2_ < 0.8))[tsel].mean()),
        np.percentile(fa[m], [5, 25, 50, 75, 95]).round(2)), flush=True)
    return s1, s2_, fa
def solve(tsel, free, hold, lam, iters, tag):
    """ARAP (+ fibre term) on the triangles tsel ; unknown nodes `free` ; nodes `hold` are kept at their current (u, v) by a strong pin."""
    global u, v
    At = np.where(tsel, area, 0.0); sA = sp.diags(At); pin = np.zeros(N); pin[hold] = 1e4
    if a.fixw5 > 0: pin[far & free] = np.maximum(pin[far & free], a.fixw5)
    tu = np.where(hold, u, cx); tv = np.where(hold, v, cy)
    Lu = (Dx.T @ sA @ Dx + Dy.T @ sA @ Dy + sp.diags(eps + pin)).tocsc(); Lv = (Lu + lam * (Ff.T @ sp.diags(At * wtri) @ Ff)).tocsc()
    su = factorized(Lu[free][:, free]); sv = factorized(Lv[free][:, free]); Dxk = Dx[:, free]; Dyk = Dy[:, free]
    for it in range(iters):
        j11 = Dx @ u; j12 = Dy @ u; j21 = Dx @ v; j22 = Dy @ v; rt = np.arctan2(j21 - j12, j11 + j22); c_, s_ = np.cos(rt), np.sin(rt)
        u[free] = su((Dxk.T @ (At * c_) + Dyk.T @ (At * -s_)) + ((eps + pin) * tu)[free]); v[free] = sv((Dxk.T @ (At * s_) + Dyk.T @ (At * c_)) + ((eps + pin) * tv)[free])
        if it in (0, 19) or it == iters - 1: stats('%s it %d' % (tag, it + 1), tsel)
stats('start (stage-1 triangles)', t1)
solve(t1, k1, np.zeros(N, bool), a.lam, a.iters, 'stage 1')
if (k2 & ~k1).any(): solve(t2, k2, k1, 0.0, 60, 'stage 2')
s1, s2_, fa = stats('final, all triangles', t2); stats('final, stage-1 triangles', t1)
uv = np.stack([u, v], 1); d = uv - np.stack([cx, cy], 1); fl = k1 & (srcn[ny, nx] == 2); res = np.linalg.norm(d[far & k1], axis=1)
print('W5 far from the hinge (x > 2700): displacement px median %.2f p90 %.2f max %.2f' % (np.median(res), np.percentile(res, 90), res.max()))
print('displacement of flank nodes (px): dx pct 5/50/95 %s dy pct 5/50/95 %s' % (np.percentile(d[fl, 0], [5, 50, 95]).round(1), np.percentile(d[fl, 1], [5, 50, 95]).round(1)))
np.savez_compressed(a.out, ny=ny, nx=nx, step=st, u=u, v=v, keep=k2, trusted=k1, T=T[t2], s1=s1[t2], s2=s2_[t2], fib_res=fa[t2], wtri=wtri[t2], th=np.degrees(th)[t2], area=area[t2], lam=a.lam, cutmask=cutmask)
print('FIBFLAT_DONE', a.out, '%.0fs' % (time.time() - t0))
