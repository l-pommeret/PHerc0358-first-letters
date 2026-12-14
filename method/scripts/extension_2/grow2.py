"""grow2.py : pile-following grower of ONE lamella face on a chart canvas (CT only, no ink input).
Each iteration: the known surface is extrapolated (local planes, from grow3d.py of fable0358_feuille), a slab of the CT is straightened on it, and the
horizon is extended by pile.follow(): least-squares horizon that follows the slopes of the CT layering (structure tensor averaged over the pile),
locked on a measured air->papyrus face wherever exactly one lies within R voxels of it ; where no face can be locked (contact, hidden face) the surface is
carried by the layering itself, so the growth never stops at a contact and never tears.
 init OUT.npz y0,y1,x0,x1 [SEEDEXPR]     canvas window in the chart coordinates of X5b ; SEEDEXPR (yy, xx) restricts the known part (validation)
 loop IN.npz OUTPREFIX n [reach=200] [step=150] [half=48] [stg=4]
State: P (3,H,W zyx), S known, cls (0 X5b, 2 locked air face, 3 locked joint, 4 carried by the layering), it, win, sgn, n."""
import sys, os, time, subprocess
sys.dont_write_bytecode = True
import pile
from pile import *
from grow_deroule import plane_extrap, normals
PY = sys.executable

def fast_extrap(P, S, st=8, sig=(16, 40, 100), reach=200):
    """local weighted plane fit of the three coordinates over the known support, evaluated up to `reach` px beyond it (cascade of scales, small scales win
    near the edge). Same principle as plane_extrap (fable0358_feuille), moments shared between the coordinates, coarser grid."""
    Sc = S[::st, ::st]; w = Sc.astype(np.float64); H, W = w.shape; dist = ndi.distance_transform_edt(~Sc) * st
    ys, xs = np.nonzero(dist <= reach + 4 * st); r0, r1, q0, q1 = max(ys.min() - 4, 0), min(ys.max() + 5, H), max(xs.min() - 4, 0), min(xs.max() + 5, W)
    out = np.full((3, H, W), np.nan, np.float32); mean = np.nanmean(P[:, S], axis=1)
    A = [np.where(Sc, P[c][::st, ::st] - mean[c], 0).astype(np.float64) for c in range(3)]
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing='ij')
    for s in sig[::-1]:
        s_ = s / st; G = lambda v: ndi.gaussian_filter(v, s_, mode='constant', truncate=3.0)
        m0 = G(w); ok = m0 > 1e-4; d0 = np.maximum(m0, 1e-12); ex = G(w * xx) / d0; ey = G(w * yy) / d0
        cxx = G(w * xx * xx) / d0 - ex * ex; cxy = G(w * xx * yy) / d0 - ex * ey; cyy = G(w * yy * yy) / d0 - ey * ey; reg = (0.01 * s_) ** 2; det = (cxx + reg) * (cyy + reg) - cxy * cxy
        use = ok & (dist <= min(reach, 3.0 * s))
        for c in range(3):
            ez = G(A[c]) / d0; cxz = G(A[c] * xx) / d0 - ex * ez; cyz = G(A[c] * yy) / d0 - ey * ez
            gx = ((cyy + reg) * cxz - cxy * cyz) / det; gy = ((cxx + reg) * cyz - cxy * cxz) / det; est = ez + gx * (xx - ex) + gy * (yy - ey) + mean[c]; out[c][use] = est[use]
    out[:, dist > reach] = np.nan
    Hf, Wf = S.shape; yf, xf = np.meshgrid(np.arange(Hf, dtype=np.float32) / st, np.arange(Wf, dtype=np.float32) / st, indexing='ij')
    f = np.isfinite(out[0]); idx = ndi.distance_transform_edt(~f, return_distances=False, return_indices=True)
    full = np.stack([ndi.map_coordinates(out[c][idx[0], idx[1]], [yf, xf], order=1, mode='nearest') for c in range(3)]); ff = ndi.map_coordinates(f.astype(np.float32), [yf, xf], order=1, mode='nearest') > 0.999
    full[:, ~ff] = np.nan; return full.astype(np.float32)

def node_normals(Pn, sgn):
    f = np.isfinite(Pn[0]); Pz = np.where(f, Pn, 0); w = ndi.gaussian_filter(f.astype(np.float32), 1.5); Q = np.stack([ndi.gaussian_filter(Pz[c], 1.5) / np.maximum(w, 1e-6) for c in range(3)])
    dy = np.stack([np.gradient(Q[c], axis=0) for c in range(3)]); dx = np.stack([np.gradient(Q[c], axis=1) for c in range(3)])
    n = np.cross(dy, dx, axis=0); n /= np.linalg.norm(n, axis=0, keepdims=True) + 1e-9; n *= sgn
    bad = ~ndi.binary_erosion(f, iterations=2)
    if bad.any() and (~bad & f).any():
        idx = ndi.distance_transform_edt(bad | ~f, return_distances=False, return_indices=True); n = n[:, idx[0], idx[1]]
    return n.astype(np.float32)

def iteration(s, half, reach, STEP, stg, R=2.5, nbend=3):
    P = s['P']; S = s['S']; roi = s['roi']; sgn = float(s['sgn']); H, W = S.shape; t0 = time.time(); n_it = int(s['n'])
    recent = S if n_it < 2 else (S & (s['it'] >= n_it - 1) & (s['it'] > 0))
    if not recent.any(): return None
    # work window: bounding box of what can grow
    front = recent & ~ndi.binary_erosion(S, iterations=2); ys, xs = np.nonzero(front); m = reach + 120
    r0 = max(0, ys.min() - m); r0 -= r0 % 64; q0 = max(0, xs.min() - m); q0 -= q0 % 64; r1 = min(H, ys.max() + m); q1 = min(W, xs.max() + m); sl = (slice(r0, r1), slice(q0, q1)); sl3 = (slice(None),) + sl
    Sw = S[sl]; Pw = P[sl3]
    Pc = fast_extrap(Pw, Sw, reach=reach); f = np.isfinite(Pc[0]); new = f & roi[sl] & ~Sw
    if n_it >= 2: new &= ndi.distance_transform_edt(~recent[sl]) <= reach + 80
    if new.sum() < 200: return None
    band = f & (ndi.distance_transform_edt(~new) <= 64) & (roi[sl] | Sw); t1 = time.time()
    # node grid
    nd = (slice(None, None, stg), slice(None, None, stg)); nd3 = (slice(None),) + nd
    Pn = Pc[nd3].copy(); bn = band[nd]; Sn = Sw[nd] & bn; Pk = np.where(Sn, Pw[nd3], 0); Nn = node_normals(np.where(bn, Pn, np.nan), sgn)
    pile.ST = stg; CS = max(1, 8 // stg); Hs, Ws = bn.shape; off = np.zeros((Hs, Ws), np.float32); D = 2 * half + 1
    tr = tf = 0.0
    for sub in range(nbend + 1):
        Pg = Pn - off[None] * Nn; ta = time.time(); slab, GS = render_slab(Pg, Nn, bn, half, st=1, B=256 // stg, KS=2); tb = time.time(); tr += tb - ta
        ty, tx, E = slopes3d(GS, np.where(bn, Pg, np.nan), Nn, half, sk=4.0, sl=8.0 / stg, CS=CS); del GS; valid = bn & (slab[half] > 0)
        seed = np.where(Sn & valid, half + np.sum((Pg - Pk) * Nn, axis=0), np.nan).astype(np.float32); seed[(seed < 4) | (seed > D - 5)] = np.nan
        if sub == nbend: break
        # slope-only horizon up to a growing distance, then re-centre the guide on it
        dom = ndi.minimum_filter(valid.astype(np.uint8), 3)[::CS, ::CS] > 0; cp = coarse_pins(seed, CS); pin = np.isfinite(cp) & dom
        if pin.sum() < 5: break
        lab, n = ndi.label(dom); keep = np.unique(lab[pin]); dom &= np.isin(lab, keep[keep > 0])
        dist = ndi.distance_transform_edt(~pin) * CS * stg; idx = ndi.distance_transform_edt(~pin, return_distances=False, return_indices=True)
        act = dom & (dist <= STEP * (sub + 1) / nbend + 20); h0 = np.where(pin, cp, cp[idx[0], idx[1]]).astype(np.float32)
        hs, _ = solve(ty, tx, E, h0, pin, act, CS=CS, niter=6); hs = np.clip(hs, 6, D - 7); known = act | pin
        idx = ndi.distance_transform_edt(~known, return_distances=False, return_indices=True); d = (np.where(known, hs, 0)[idx[0], idx[1]] - half)
        d = ndi.gaussian_filter(d.astype(np.float32), 1.0); off += upsample(d, (Hs, Ws), CS); tf += time.time() - tb; del slab
    X, C = candidates_par(slab, tile=128 if stg == 4 else 256); del slab; t3 = time.time()
    hfin, cls, rnd = follow(X, C, ty, tx, E, valid, seed, CS=CS, R=R, STEP=max(40, STEP // 3), rounds=4, refine=1, joints=False, verbose=False, hmin=8, hmax=D - 9)
    t4 = time.time()
    got = (cls >= 2) & np.isfinite(hfin) & ~Sn & roi[sl][nd]
    known = np.isfinite(hfin) & (cls > 0); idx = ndi.distance_transform_edt(~known, return_distances=False, return_indices=True)
    Pfin = Pg - (np.where(known, hfin, half)[None] - half) * Nn; Pfin = Pfin[:, idx[0], idx[1]]
    Hb, Wb = r1 - r0, q1 - q0; yy, xx = np.meshgrid(np.arange(Hb, dtype=np.float32) / stg, np.arange(Wb, dtype=np.float32) / stg, indexing='ij')
    kup = ndi.map_coordinates(known.astype(np.float32), [yy, xx], order=1, mode='nearest') > 0.999; nup = ndi.map_coordinates(got.astype(np.float32), [yy, xx], order=1, mode='nearest') > 0.01
    cup = cls[np.clip(np.round(yy).astype(int), 0, Hs - 1), np.clip(np.round(xx).astype(int), 0, Ws - 1)]
    take = kup & nup & ~Sw & roi[sl] & band; yn, xn = np.nonzero(take)
    for c in range(3): P[c, yn + r0, xn + q0] = ndi.map_coordinates(Pfin[c], [yy[yn, xn], xx[yn, xn]], order=1, mode='nearest')
    S[yn + r0, xn + q0] = True; s['cls'][yn + r0, xn + q0] = np.maximum(cup[yn, xn], 2); s['it'][yn + r0, xn + q0] = n_it + 1; s['n'] = n_it + 1
    a = len(yn) * MM2; lk = int((cup[yn, xn] == 2).sum()) * MM2
    print('ITER %d : +%.1f mm2 (locked air face %.1f, carried %.1f) ; total %.1f mm2 ; band %.0f mm2 ; guide bent by up to %.0f voxels ; %.0fs (extrap %.0f render %.0f slopes+solve %.0f cand %.0f follow %.0f)' % (n_it + 1, a, lk, a - lk, S.sum() * MM2, band.sum() * MM2, np.abs(off[bn]).max(), time.time() - t0, t1 - t0, tr, tf, t3 - t1 - tr - tf, t4 - t3), flush=True)
    return a

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'init':
        out = sys.argv[2]; y0, y1, x0, x1 = map(int, sys.argv[3].split(',')); g = np.load(f'{T0}/keep/XK_meshchart.npz'); P0 = g['P']; V0 = g['valid']; N0 = g['N']
        H, W = y1 - y0, x1 - x0; P = np.full((3, H, W), np.nan, np.float32); S = np.zeros((H, W), bool)
        ya, yb = max(y0, 0), min(y1, V0.shape[0]); xa, xb = max(x0, 0), min(x1, V0.shape[1])
        S[ya - y0:yb - y0, xa - x0:xb - x0] = V0[ya:yb, xa:xb]; P[:, ya - y0:yb - y0, xa - x0:xb - x0] = P0[:, ya:yb, xa:xb]; P[:, ~S] = np.nan
        roi = np.ones((H, W), bool)
        if len(sys.argv) > 4:
            yy, xx = np.meshgrid(np.arange(y0, y1), np.arange(x0, x1), indexing='ij'); S &= np.broadcast_to(eval(sys.argv[4]), (H, W)); P[:, ~S] = np.nan
        Nn = np.zeros((3, H, W), np.float32); Nn[:, ya - y0:yb - y0, xa - x0:xb - x0] = N0[:, ya:yb, xa:xb].astype(np.float32)
        Si = ndi.binary_erosion(S, iterations=8); Pz = np.where(S, P, 0)
        dy = np.stack([np.gradient(Pz[c], axis=0) for c in range(3)]); dx = np.stack([np.gradient(Pz[c], axis=1) for c in range(3)]); n = np.cross(dy, dx, axis=0)
        sgn = float(np.sign(np.median(np.sum(n * Nn, axis=0)[Si])))
        np.savez(out, P=P, S=S, cls=np.zeros((H, W), np.uint8), it=np.zeros((H, W), np.int16), win=np.array([y0, y1, x0, x1]), roi=roi, sgn=sgn, n=0)
        print('init', (H, W), 'known mm2 %.1f' % (S.sum() * MM2), 'sgn', sgn)
    elif mode == 'loop':
        s = dict(np.load(sys.argv[2])); pref = sys.argv[3]; n = int(sys.argv[4]); reach = int(sys.argv[5]) if len(sys.argv) > 5 else 200; STEP = int(sys.argv[6]) if len(sys.argv) > 6 else 150
        half = int(sys.argv[7]) if len(sys.argv) > 7 else 48; stg = int(sys.argv[8]) if len(sys.argv) > 8 else 4; RELAX = int(os.environ.get('RELAX', '2')); dirty = False
        def relax(s):
            np.savez(f'{pref}_pre.npz', **s)
            o = subprocess.run([PY, f'{HERE}/relax.py', f'{pref}_pre.npz', f'{pref}_last.npz', '8', '40'], capture_output=True, text=True); print('   relax:', o.stdout.strip().split('\n')[-1], o.stderr[-300:], flush=True)
            r = dict(np.load(f'{pref}_last.npz')); r.pop('srcy', None); r.pop('srcx', None); os.remove(f'{pref}_pre.npz'); return r
        small = 0
        for i in range(n):
            got = iteration(s, half, reach, STEP, stg)
            if got is None: print('nothing left to try'); break
            dirty = True
            if RELAX and (i + 1) % RELAX == 0: s = relax(s); dirty = False
            elif (i + 1) % 2 == 0: np.savez(f'{pref}_last.npz', **s)
            small = small + 1 if got < 1.0 else 0
            if small >= 2: print('growth exhausted'); break
        if dirty and RELAX: s = relax(s)
        elif dirty: np.savez(f'{pref}_last.npz', **s)
        print('LOOP_DONE iterations', int(s['n']), 'total mm2 %.1f' % (s['S'].sum() * MM2), flush=True)
