"""relimb.py init|slab|merge ... : iterative re-charting of the limb face a = f(c, b) (frame o, tr, tc, n ; air on the +a side).
 init  FRAME.npz LQ_geom.npz LS_meta.npz STATE.npz c0,c1,b0,b1          : state from the first-pass peel (heights in stack index k <-> a = a_hi - k)
 slab  FRAME.npz STATE.npz OUT_stack.npy [half=36] [reach=260]           : local-plane extrapolation a_ext of the surface, CT slab around it
                                                                            (plane half = a_ext, index increasing into the papyrus = decreasing a)
 merge STATE.npz STACK.npy LAYERS.npz PEEL.npz OUT_STATE.npz             : peeled surface (stack index) -> absolute a ; class of each crossing (1 air, 2 seam)"""
import sys, os, numpy as np
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
mode = sys.argv[1]
def plane_extrap(A, S, st=4, sig=(10, 30, 90), reach=260):
    """local weighted plane fit (gaussian weights) of A over support S, evaluated everywhere ; cascade of scales (fine where data are near)."""
    a = np.where(S, A, 0).astype(np.float64)[::st, ::st]; w = S[::st, ::st].astype(np.float64); H, W = w.shape
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing='ij'); out = np.full((H, W), np.nan); dist = ndi.distance_transform_edt(~S[::st, ::st]) * st
    for s in sig[::-1]:
        s_ = s / st; G = lambda v: ndi.gaussian_filter(v, s_, mode='constant')
        m0 = G(w); mx = G(w * xx); my = G(w * yy); mxx = G(w * xx * xx); mxy = G(w * xx * yy); myy = G(w * yy * yy); mz = G(a); mxz = G(a * xx); myz = G(a * yy)
        # centre the moments at each pixel
        ok = m0 > 1e-6; ex = np.where(ok, mx / np.maximum(m0, 1e-12), 0); ey = np.where(ok, my / np.maximum(m0, 1e-12), 0); ez = np.where(ok, mz / np.maximum(m0, 1e-12), 0)
        cxx = mxx / np.maximum(m0, 1e-12) - ex * ex; cxy = mxy / np.maximum(m0, 1e-12) - ex * ey; cyy = myy / np.maximum(m0, 1e-12) - ey * ey
        cxz = mxz / np.maximum(m0, 1e-12) - ex * ez; cyz = myz / np.maximum(m0, 1e-12) - ey * ez
        reg = (0.15 * s_) ** 2; det = (cxx + reg) * (cyy + reg) - cxy * cxy
        gx = ((cyy + reg) * cxz - cxy * cyz) / det; gy = ((cxx + reg) * cyz - cxy * cxz) / det
        est = ez + gx * (xx - ex) + gy * (yy - ey)
        use = ok & (m0 > 0.02 * (2 * np.pi * s_ * s_) ** 0 * 0 + 1e-4) & (dist <= min(reach, 3.0 * s))
        out[use] = est[use]
    out[dist > reach] = np.nan
    full = np.repeat(np.repeat(out, st, 0), st, 1)[:A.shape[0], :A.shape[1]]
    f = np.isfinite(full); full = np.where(f, ndi.gaussian_filter(np.where(f, full, 0), 3) / np.maximum(ndi.gaussian_filter(f.astype(np.float64), 3), 1e-6), np.nan); full[~f] = np.nan
    return full.astype(np.float32)
if mode == 'init':
    f = np.load(sys.argv[2]); g = np.load(sys.argv[3]); m = np.load(sys.argv[4]); out = sys.argv[5]; c0, c1, b0, b1 = map(int, sys.argv[6].split(','))
    A0, A1, B0, B1, C0, C1 = map(int, m['box']); ahi = int(m['a_hi']); H, W = c1 - c0, b1 - b0
    A = np.full((H, W), np.nan, np.float32); S = np.zeros((H, W), bool); cls = np.zeros((H, W), np.uint8)
    hr = g['hraw'].astype(np.float32); sup = g['support']; ys, xs = np.nonzero(sup); A[ys + C0 - c0, xs + B0 - b0] = ahi - hr[ys, xs]; S[ys + C0 - c0, xs + B0 - b0] = True; cls[S] = 1
    np.savez_compressed(out, A=A, S=S, cls=cls, grid=np.array([c0, c1, b0, b1])); print('init support mm2', S.sum() * 9.362e-3 ** 2)
elif mode == 'slab':
    from multiprocessing import get_context
    from samp import sample
    f = np.load(sys.argv[2]); s = np.load(sys.argv[3]); out = sys.argv[4]; half = int(sys.argv[5]) if len(sys.argv) > 5 else 36; reach = int(sys.argv[6]) if len(sys.argv) > 6 else 260
    o, tr, tc, n = [f[k].astype(np.float64) for k in ('o', 'tr', 'tc', 'n')]; c0, c1, b0, b1 = map(int, s['grid']); A = s['A']; S = s['S']; H, W = A.shape
    aext = plane_extrap(A, S, reach=reach)
    if 'mask' in s.files: aext[~s['mask']] = np.nan          # optional region-of-interest mask of the state
    np.save(out.replace('.npy', '_aext.npy'), aext); valid = np.isfinite(aext); RB, CB = 48, 256; js = np.arange(-half, half + 1, dtype=np.float32)
    def work(rc):
        r0, q0 = rc; r1 = min(H, r0 + RB); q1 = min(W, q0 + CB); v = valid[r0:r1, q0:q1]
        res = np.zeros((2 * half + 1, r1 - r0, q1 - q0), np.uint8)
        ys, xs = np.nonzero(v); cc = (ys + r0 + c0).astype(np.float32); bb = (xs + q0 + b0).astype(np.float32); aa = aext[r0:r1, q0:q1][v]
        base = o[None] + cc[:, None] * tc[None] + bb[:, None] * n[None]
        pts = base[None] + (aa[None, :] - js[:, None])[..., None] * tr[None, None]
        vals, _ = sample(pts.astype(np.float32)); res[:, ys, xs] = np.clip(vals + .5, 0, 255).astype(np.uint8)
        return rc, res
    arr = np.lib.format.open_memmap(out, mode='w+', dtype='u1', shape=(2 * half + 1, H, W))
    jobs = [(r, q) for r in range(0, H, RB) for q in range(0, W, CB) if valid[r:r + RB, q:q + CB].any()]
    with get_context("fork").Pool(int(os.environ.get('NPROC', '8'))) as pool:
        for i, (rc, res) in enumerate(pool.imap_unordered(work, jobs)):
            arr[:, rc[0]:rc[0] + res.shape[1], rc[1]:rc[1] + res.shape[2]] = res
            if i % 100 == 0: print('block', i, '/', len(jobs), flush=True)
    arr.flush(); print('SLAB_DONE valid mm2', valid.sum() * 9.362e-3 ** 2, 'nonzero centre', float((np.asarray(arr[half]) > 0).mean()))
elif mode == 'regrid':
    # relimb.py regrid STATE.npz OUT.npz c0,c1,b0,b1 : same state on another (larger) grid
    s = np.load(sys.argv[2]); c0, c1, b0, b1 = map(int, sys.argv[4].split(',')); oc0, oc1, ob0, ob1 = map(int, s['grid']); H, W = c1 - c0, b1 - b0
    A = np.full((H, W), np.nan, np.float32); S = np.zeros((H, W), bool); cls = np.zeros((H, W), np.uint8)
    ys = slice(oc0 - c0, oc1 - c0); xs = slice(ob0 - b0, ob1 - b0); A[ys, xs] = s['A']; S[ys, xs] = s['S']; cls[ys, xs] = s['cls']
    np.savez_compressed(sys.argv[3], A=A, S=S, cls=cls, grid=np.array([c0, c1, b0, b1])); print('regrid', A.shape, 'support mm2', S.sum() * 9.362e-3 ** 2)
elif mode == 'merge':
    s = np.load(sys.argv[2]); st = np.load(sys.argv[3], mmap_mode='r'); lay = np.load(sys.argv[4]); peel = np.load(sys.argv[5]); out = sys.argv[6]
    aext = np.load(sys.argv[3].replace('.npy', '_aext.npy')); D, H, W = st.shape; half = D // 2; stp = int(peel['stride'])
    hh = peel['heights'][0].astype(np.float32); hf = np.repeat(np.repeat(hh, stp, 0), stp, 1)[:H, :W]
    k = lay['sub'].astype(np.float32); y = lay['y'].astype(np.int64); x = lay['x'].astype(np.int64); cl = lay['cls'] if 'cls' in lay.files else np.ones(len(k), np.uint8)
    m = np.isfinite(hf); prior = np.where(m, hf, 0); w = m.astype(np.float32); pr = ndi.uniform_filter(prior, 5) / np.maximum(ndi.uniform_filter(w, 5), 1e-6); near = ndi.uniform_filter(w, 5) > 0.15
    d = np.abs(k - pr[y, x]); ok = near[y, x] & (d <= 1.5)
    # best candidate per pixel
    order = np.lexsort((d[ok], (y[ok] * W + x[ok]))); yy = y[ok][order]; xx = x[ok][order]; kk = k[ok][order]; cc = cl[ok][order]; first = np.r_[True, (yy[1:] * W + xx[1:]) != (yy[:-1] * W + xx[:-1])]
    A = np.full((H, W), np.nan, np.float32); S = np.zeros((H, W), bool); cls = np.zeros((H, W), np.uint8)
    A[yy[first], xx[first]] = aext[yy[first], xx[first]] - (kk[first] - half); S[yy[first], xx[first]] = True; cls[yy[first], xx[first]] = cc[first]
    old = s['S']; print('merge: support mm2 %.2f (air %.2f, seam %.2f) ; previous %.2f ; old pixels kept %.3f ; |dA| on common median %.2f p95 %.2f' % (
        S.sum() * 9.362e-3 ** 2, (cls == 1).sum() * 9.362e-3 ** 2, (cls == 2).sum() * 9.362e-3 ** 2, old.sum() * 9.362e-3 ** 2, float((S & old).sum() / max(old.sum(), 1)),
        float(np.median(np.abs(A - s['A'])[S & old])) if (S & old).any() else -1, float(np.percentile(np.abs(A - s['A'])[S & old], 95)) if (S & old).any() else -1))
    np.savez_compressed(out, A=A, S=S, cls=cls, grid=s['grid'])
if mode == "initmap":
    # relimb.py initmap STATE.npz STACK.npy OUT_init.npy : heights of the current state in the index of a slab stack (for peel_fix.py)
    s = np.load(sys.argv[2]); aext = np.load(sys.argv[3].replace('.npy', '_aext.npy')); st = np.load(sys.argv[3], mmap_mode='r'); half = st.shape[0] // 2
    h = np.where(s['S'], half + (aext - s['A']), np.nan).astype(np.float32); h[(h < 1) | (h > st.shape[0] - 2)] = np.nan; np.save(sys.argv[4], h); print('init map px', int(np.isfinite(h).sum()))
elif mode == 'merge2':
    # relimb.py merge2 STATE.npz STACK.npy PEELFIX.npz OUT_STATE.npz : old pixels unchanged ; new pixels from the incremental peel (stride grid, refined to full res)
    s = np.load(sys.argv[2]); st = np.load(sys.argv[3], mmap_mode='r'); p = np.load(sys.argv[4]); lay = np.load(sys.argv[3].replace('.npy', '_layers.npz')); out = sys.argv[5]
    aext = np.load(sys.argv[3].replace('.npy', '_aext.npy')); D, H, W = st.shape; half = D // 2; stp = int(p['stride'])
    hh = p['heights'].astype(np.float32); hf = np.repeat(np.repeat(hh, stp, 0), stp, 1)[:H, :W]
    k = lay['sub'].astype(np.float32); y = lay['y'].astype(np.int64); x = lay['x'].astype(np.int64); cl = lay['cls']
    m = np.isfinite(hf); prior = np.where(m, hf, 0); w = m.astype(np.float32); pr = ndi.uniform_filter(prior, 5) / np.maximum(ndi.uniform_filter(w, 5), 1e-6); near = ndi.uniform_filter(w, 5) > 0.15
    d = np.abs(k - pr[y, x]); ok = near[y, x] & (d <= 1.5)
    order = np.lexsort((d[ok], (y[ok] * W + x[ok]))); yy = y[ok][order]; xx = x[ok][order]; kk = k[ok][order]; cc = cl[ok][order]; first = np.r_[True, (yy[1:] * W + xx[1:]) != (yy[:-1] * W + xx[:-1])]
    A = s['A'].copy(); S = s['S'].copy(); cls = s['cls'].copy(); yn = yy[first]; xn = xx[first]; newm = ~S[yn, xn]
    A[yn[newm], xn[newm]] = aext[yn[newm], xn[newm]] - (kk[first][newm] - half); cls[yn[newm], xn[newm]] = cc[first][newm]; S[yn[newm], xn[newm]] = True
    print('merge2: support mm2 %.2f (air %.2f, seam %.2f) ; previous %.2f' % (S.sum() * 9.362e-3 ** 2, (cls == 1).sum() * 9.362e-3 ** 2, (cls == 2).sum() * 9.362e-3 ** 2, s['S'].sum() * 9.362e-3 ** 2))
    np.savez_compressed(out, A=A, S=S, cls=cls, grid=s['grid'])
