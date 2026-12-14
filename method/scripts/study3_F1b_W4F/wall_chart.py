"""wall_chart.py OUT.npz TRACES.npz [TRACES.npz ...] [--umax 1500] [--flat 380] : reference chart of the F1 sheet through the left fold and up the wall,
from curves traced in parallel native sections (wall_trace.py). Curves are aligned section to section by the shift of arc length that minimises
their in-plane distance (generators of the fold ~ along c), then interpolated between sections. Chart rows = v (voxels along c, 1 px), columns =
arc length, flipped so that the image has the orientation of F1 (seen from the air side, not mirrored). Only a REFERENCE: the face itself is
re-extracted afterwards by peeling inside a thick slab around this chart."""
import sys, os, argparse, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('traces', nargs='+'); ap.add_argument('--umax', type=int, default=1500); ap.add_argument('--flat', type=int, default=380)
ap.add_argument('--minlen', type=int, default=450); ap.add_argument('--vpad', type=int, default=40); a = ap.parse_args()
curves = {}; fr = None
for f in a.traces:
    z = np.load(f); fr = {k: z[k] for k in ('p0', 'd', 'n', 'c')}; s0 = float(z['s0']); t0 = float(z['t0'])
    for k in z.files:
        if not k.startswith('c') or k == 'c': continue
        v = float(k[1:]); pts = z[k]; f1 = z['f' + k[1:]]
        L = np.r_[0, np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))]
        # cut the tail where the tracker was only coasting
        last = np.nonzero(pts[:, 2] > 0)[0]; 
        if len(last) == 0: continue
        pts = pts[:last[-1] + 1]; L = L[:last[-1] + 1]
        if L[-1] < a.minlen or pts[:, 2].mean() < 0.6: print('skip v', v, 'len', round(L[-1]), 'found', round(float(pts[:, 2].mean()), 2)); continue
        xs = ndi.gaussian_filter1d(pts[:, 0], 5, mode='nearest') + s0; ts = ndi.gaussian_filter1d(pts[:, 1], 5, mode='nearest') + t0
        # flat part from the F1 trace: binned median of t over s, to the right (smaller s) of the tracking start
        fs_ = f1[:, 0] + s0; ft_ = f1[:, 1] + t0; sst = xs[0]; grid = np.arange(sst - a.flat, sst, 4.0); tm = np.full(len(grid), np.nan)
        for i, gq in enumerate(grid):
            m = np.abs(fs_ - gq) < 4
            if m.sum() >= 2: tm[i] = np.median(ft_[m])
        ok = np.isfinite(tm)
        if ok.sum() < 8: print('skip v', v, 'no flat part'); continue
        tm = np.interp(grid, grid[ok], tm[ok]); tm = ndi.gaussian_filter1d(tm, 3, mode='nearest')
        cs = np.r_[grid, xs]; ct_ = np.r_[tm, ts]
        Lc = np.r_[0, np.cumsum(np.hypot(np.diff(cs), np.diff(ct_)))]; u = np.arange(0, Lc[-1]); curves[v] = (np.interp(u, Lc, cs), np.interp(u, Lc, ct_), float(np.interp(sst, cs[:len(grid) + 1], Lc[:len(grid) + 1])))
vs = sorted(curves); print('usable sections', len(vs), vs)
# alignment: u-origin of each curve; reference = section closest to v = 0, origin at its tracking start
ref = min(vs, key=abs); org = {ref: curves[ref][2]}
def best_shift(A, B, oa, ob):
    """shift delta added to B's arc length so that B(u + ob + delta) ~ A(u + oa) on the overlap (fold + beginning of the wall)."""
    best = (1e9, 0)
    for dl in range(-160, 161, 2):
        ua = np.arange(-150, 900, 5.0); ia = ua + oa; ib = ua + ob + dl
        m = (ia >= 0) & (ia < len(A[0]) - 1) & (ib >= 0) & (ib < len(B[0]) - 1)
        if m.sum() < 60: continue
        dd = np.hypot(np.interp(ia[m], np.arange(len(A[0])), A[0]) - np.interp(ib[m], np.arange(len(B[0])), B[0]), np.interp(ia[m], np.arange(len(A[1])), A[1]) - np.interp(ib[m], np.arange(len(B[1])), B[1]))
        sc = np.median(dd)
        if sc < best[0]: best = (sc, dl)
    return best
i0 = vs.index(ref)
for rng_ in (range(i0 + 1, len(vs)), range(i0 - 1, -1, -1)):
    prev = ref
    for i in rng_:
        v = vs[i]; sc, dl = best_shift(curves[prev], curves[v], org[prev], curves[v][2]); org[v] = curves[v][2] + dl
        print(f'v {v:+.0f}: shift vs start-based origin {dl:+d} px, median in-plane distance to neighbour {sc:.1f} px, length {len(curves[v][0])}', flush=True); prev = v
# chart
U0, U1 = -a.flat + 20, a.umax; W = U1 - U0; vmin, vmax = int(vs[0]) - a.vpad, int(vs[-1]) + a.vpad; H = vmax - vmin
S = np.full((len(vs), W), np.nan, np.float32); Tt = np.full((len(vs), W), np.nan, np.float32); uu = np.arange(U0, U1, dtype=np.float64)
for i, v in enumerate(vs):
    cs, ct_, _ = curves[v]; idx = uu + org[v]; m = (idx >= 0) & (idx <= len(cs) - 1); S[i, m] = np.interp(idx[m], np.arange(len(cs)), cs); Tt[i, m] = np.interp(idx[m], np.arange(len(cs)), ct_)
rows = np.arange(vmin, vmax, dtype=np.float64); Sf = np.full((H, W), np.nan, np.float32); Tf = np.full((H, W), np.nan, np.float32)
va = np.array(vs)
for j in range(W):
    ok = np.isfinite(S[:, j])
    if ok.sum() < 2: continue
    m = (rows >= va[ok][0] - a.vpad) & (rows <= va[ok][-1] + a.vpad)
    Sf[m, j] = np.interp(rows[m], va[ok], S[ok, j]); Tf[m, j] = np.interp(rows[m], va[ok], Tt[ok, j])
valid = np.isfinite(Sf); 
# smooth along v a little (sections are 50 px apart) and compute tangent / air normal in the section plane
def sm(x): 
    w = ndi.gaussian_filter(valid.astype(np.float32), (12, 2)); return ndi.gaussian_filter(np.where(valid, x, 0), (12, 2)) / np.maximum(w, 1e-6)
Sf = np.where(valid, sm(Sf), 0); Tf = np.where(valid, sm(Tf), 0)
ds_ = np.gradient(Sf, axis=1); dt_ = np.gradient(Tf, axis=1); nrm = np.maximum(np.hypot(ds_, dt_), 1e-6); tx = ds_ / nrm; ty = dt_ / nrm; ax_ = ty; ay_ = -tx      # air side
p0, d, n, c = (fr[k].astype(np.float64) for k in ('p0', 'd', 'n', 'c'))
P = p0[:, None, None] + c[:, None, None] * rows[None, :, None] + d[:, None, None] * Sf[None] - n[:, None, None] * Tf[None]
N3 = d[:, None, None] * ax_[None] - n[:, None, None] * ay_[None]
# flip columns: image left = far end of the wall, right = flat part of F1
P = P[:, :, ::-1]; N3 = N3[:, :, ::-1]; valid = valid[:, ::-1]
valid &= ndi.binary_erosion(valid, iterations=2)
np.savez_compressed(a.out, P=P.astype(np.float32), N=N3.astype(np.float16), valid=valid, vmin=vmin, U0=U0, U1=U1, sections=va, origins=np.array([org[v] for v in vs]), stretch_u=nrm[:, ::-1].astype(np.float16), **fr)
# metric audit of the reference
dv = np.gradient(P, axis=1); du = np.gradient(P, axis=2); lv = np.linalg.norm(dv, axis=0)[valid]; lu = np.linalg.norm(du, axis=0)[valid]; cosang = ((dv * du).sum(0) / np.maximum(np.linalg.norm(dv, axis=0) * np.linalg.norm(du, axis=0), 1e-6))[valid]
print('chart', P.shape, 'valid mm2', valid.sum() * 9.362e-3 ** 2, 'stretch along rows (u) q5/50/95', np.percentile(lu, [5, 50, 95]).round(3), 'along columns (v)', np.percentile(lv, [5, 50, 95]).round(3), 'shear deg q5/50/95', np.degrees(np.arcsin(np.percentile(cosang, [5, 50, 95]))).round(1))
