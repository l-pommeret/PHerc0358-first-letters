"""prep_data.py : computes, from the public CT and the real intermediates of the study, every array shown in the video.
Outputs go to $VIDEO_WORK/cache/*.npz (default ~/.cache/pherc0358_video/cache). Run once before make_video.py.

  python prep_data.py [overview] [peel] [sections] [flatten] [stack]      (no argument = all)

Nothing here uses an ink prediction to build or place anything: the ink maps are only read (stage 'stack' copies the window
of the maps computed by repro/scripts/final_X5/x5_final.sh)."""
import os, sys, json, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(k, '8')
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import ctio

REPO = HERE.parent.parent
FINAL = REPO / 'soumission' / 'final'
PO = ctio.PO
X5MESH = FINAL / 'PHerc0358_siteB_X5.tifxyz'
X5MAPS = PO / 'fable0358_x5' / 'maps'
X5EXPORT = PO / 'fable0358_x5' / 'export'
W2MESH = PO / 'fable0358_gauche' / 'surfaces' / 'PHerc0358_fable_gauche_W2.tifxyz'
BLONG = PO / 'siteb0358_sol' / 'surfaces' / 'B_long_flat.tifxyz'
CACHE = ctio.WORK / 'cache'; CACHE.mkdir(parents=True, exist_ok=True)
SITE_B = (9900, 4100, 2600)      # zyx, ADDITIONAL_INFO s. 1
F1_SEED = (2760, 2860, 48)       # study 2: peel.py --seed 2760,2860,48 on the +-48 slab of B_long_flat (study-2 report)
JSON = json.load(open(FINAL / 'PHerc0358_siteB_X5.json'))
WIN = JSON['window_chart_px_y0_y1_x0_x1']


def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)


def mesh_crossings(P, origin, n, u, v, labels=None):
    """intersection of a grid mesh P (3,h,w) zyx with the plane (origin, normal n): crossing points of the grid edges,
    returned in plane coordinates (a along u, b along v) with the label of the nearer node."""
    s = np.tensordot(n, P - np.asarray(origin, np.float32)[:, None, None], axes=1)
    pa, pb, lab = [], [], []
    for ax in (1, 2):
        s0 = s[:-1, :] if ax == 1 else s[:, :-1]; s1 = s[1:, :] if ax == 1 else s[:, 1:]
        P0 = P[:, :-1, :] if ax == 1 else P[:, :, :-1]; P1 = P[:, 1:, :] if ax == 1 else P[:, :, 1:]
        m = np.isfinite(s0) & np.isfinite(s1) & (np.sign(s0) != np.sign(s1))
        t = s0[m] / (s0[m] - s1[m]); X = P0[:, m] + t * (P1[:, m] - P0[:, m]) - np.asarray(origin, np.float32)[:, None]
        pa.append(u @ X); pb.append(v @ X)
        if labels is not None:
            L0 = labels[:-1, :] if ax == 1 else labels[:, :-1]; L1 = labels[1:, :] if ax == 1 else labels[:, 1:]
            lab.append(np.where(t < .5, L0[m], L1[m]))
    a = np.concatenate(pa); b = np.concatenate(pb)
    return a, b, (np.concatenate(lab) if labels is not None else None)


def x5_labels(shape):
    """part of the X5 mesh each node belongs to, from the masks exported with the submission (window only):
    1 lower limb (W5), 2 flank, 3 graft of the plate (blister), 4 graft of the bottom of the fold at row 4, 0 unknown."""
    m = np.load(X5EXPORT / 'PHerc0358_siteB_X5_masks_window_half_resolution.npz')
    y0, y1, x0, x1 = m['window_y0_y1_x0_x1']; lab = np.zeros(shape, np.uint8)
    src = m['src'].astype(np.uint8).copy(); src[m['graft_plate']] = 3; src[m['graft_row4']] = 4
    ii, jj = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing='ij')
    yy = (4 * ii - y0) // 2; xx = (4 * jj - x0) // 2; ok = (yy >= 0) & (yy < src.shape[0]) & (xx >= 0) & (xx < src.shape[1])
    lab[ok] = src[yy[ok], xx[ok]]
    return lab


# ---------------------------------------------------------------------------------------------------------------- overview
def prep_overview():
    out = CACHE / 'overview.npz'
    if out.exists(): return
    log('overview')
    z0, y0, x0 = SITE_B
    ax = ctio.level4_slice_z(z0); cor = ctio.level4_slice_y(y0)
    P, step, meta = ctio.read_tifxyz(X5MESH); lab = x5_labels(P.shape[1:])
    ok = np.all(np.isfinite(P), 0); pts = P[:, ok][:, ::7]
    # native axial slice through site B with the X5 trace
    a, b, l = mesh_crossings(P, (z0, 0, 0), np.array([1, 0, 0], np.float32), np.array([0, 1, 0], np.float32), np.array([0, 0, 1], np.float32), lab)
    ylo, yhi, xlo, xhi = 3250, 5250, 1650, 4050
    sl = ctio.load((z0, ylo, xlo), (z0 + 1, yhi, xhi))[0]
    # W2 trace in the same slice
    P2, _, _ = ctio.read_tifxyz(W2MESH)
    a2, b2, _ = mesh_crossings(P2, (z0, 0, 0), np.array([1, 0, 0], np.float32), np.array([0, 1, 0], np.float32), np.array([0, 0, 1], np.float32))
    np.savez_compressed(out, ax=ax, cor=cor, pts16=(pts / 16).astype(np.float32), native=sl, box=np.array([ylo, yhi, xlo, xhi]),
                        tr_y=a.astype(np.float32), tr_x=b.astype(np.float32), tr_l=l, w2_y=a2.astype(np.float32), w2_x=b2.astype(np.float32),
                        bbox=np.array(meta['bbox'], np.float32))
    log('overview done', ctio.STATS)


# ---------------------------------------------------------------------------------------------------------------- peel
def surface_from_tifxyz(path, y0, y1, x0, x1, seed_zyx=None):
    """same geometry as repro/scripts/study2_peel/render_thick.py: node grid -> 1 voxel per pixel, smoothed sobel normals,
    orientation fixed at the seed (N_y > 0), planes taken along -N (index increasing into the papyrus)."""
    P, step, meta = ctio.read_tifxyz(path); vm = np.all(np.isfinite(P), 0); Pm = np.nan_to_num(P, nan=-1)
    rc = np.meshgrid(np.arange(y0, y1, dtype='float32') / step, np.arange(x0, x1, dtype='float32') / step, indexing='ij')
    Q = np.stack([ndi.map_coordinates(v, rc, order=1, mode='nearest') for v in Pm])
    valid = ndi.map_coordinates(vm.astype('float32'), rc, order=1, mode='nearest') > .999
    pr = np.stack([ndi.gaussian_filter(ndi.sobel(v, axis=0) / 8, 1.5) for v in Q]); pc = np.stack([ndi.gaussian_filter(ndi.sobel(v, axis=1) / 8, 1.5) for v in Q])
    N = np.cross(pr[::-1], pc[::-1], axisa=0, axisb=0, axisc=0)[::-1]; N /= np.maximum(np.linalg.norm(N, axis=0), 1e-8)
    return Q, N, valid


def render_slab(Q, N, valid, half, B=200):
    """planes i = 0..2*half: CT at Q - (i - half) N, trilinear (as render_thick.py)."""
    C = half; npl = 2 * C + 1; H, W = valid.shape; out = np.zeros((npl, H, W), 'u1')
    for r0 in range(0, H, B):
        for c0 in range(0, W, B):
            sl = (slice(r0, min(H, r0 + B)), slice(c0, min(W, c0 + B))); v = valid[sl]
            if not v.any(): continue
            pb = Q[(slice(None),) + sl]; nn = N[(slice(None),) + sl]
            cs = np.concatenate([(pb - C * nn)[:, v], (pb + C * nn)[:, v]], 1)
            lo = np.floor(cs.min(1) - 3).astype(int); hi = np.ceil(cs.max(1) + 4).astype(int)
            blk = ctio.load(lo, hi)
            for i in range(npl):
                pts = pb - (i - C) * nn - lo[:, None, None]
                vals = ndi.map_coordinates(blk, pts, order=1, mode='constant', cval=0, prefilter=False); vals[~v] = 0
                out[i][sl] = np.clip(vals + .5, 0, 255).astype('u1')
        log('  slab rows', r0, '/', H)
    return out


def crossings(st, valid):
    """repro/scripts/study2_peel/crossings.py: air -> papyrus crossings along the plane index (threshold 100 after a lateral
    gaussian of sigma 1.5, at least two air voxels below 92 just before), sub-voxel position."""
    T, Tair, nair = 100.0, 92.0, 2
    D = st.shape[0]; buf = {}; Ys, Xs, Ss = [], [], []
    for k in range(D):
        buf[k] = ndi.gaussian_filter(st[k].astype(np.float32), 1.5)
        if k >= nair + 1:
            a = buf[k - 1]; b = buf[k]; c = (a < T) & (b >= T) & valid
            for j in range(1, nair + 1): c &= buf[k - j] < Tair
            yy, xx = np.nonzero(c); frac = np.clip((T - a[yy, xx]) / np.maximum(b[yy, xx] - a[yy, xx], 1e-3), 0, 1)
            Ys.append(yy); Xs.append(xx); Ss.append((k - 1) + frac)
        if k - nair - 1 in buf: del buf[k - nair - 1]
    return np.concatenate(Ys), np.concatenate(Xs), np.concatenate(Ss).astype(np.float32)


def peel_grow(y, x, k, H, W, seed, s=2, tol=2.0):
    """repro/scripts/study2_peel/peel.py, surface 1 only (grow from the seed), instrumented to keep the generation
    (front step) at which each pixel joins the face."""
    m = (y % s == 0) & (x % s == 0); y = y[m] // s; x = x[m] // s; k = k[m]
    Hh, Wh = (H + s - 1) // s, (W + s - 1) // s
    pix = y * Wh + x; order = np.lexsort((k, pix)); pix = pix[order]; k = k[order]
    first = np.r_[True, pix[1:] != pix[:-1]]; start = np.nonzero(first)[0]; rank = np.arange(len(pix)) - np.repeat(start, np.diff(np.r_[start, len(pix)]))
    K = int(rank.max()) + 1; X = np.full((Hh * Wh, K), np.nan, np.float32); X[pix, rank] = k
    NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    sy, sx, sk = seed; seed_p = int(sy // s) * Wh + int(sx // s)
    Hm = np.full(Hh * Wh, np.nan, np.float32); gen = np.full(Hh * Wh, -1, np.int32)
    j = int(np.nanargmin(np.abs(X[seed_p] - sk))); Hm[seed_p] = X[seed_p, j]; gen[seed_p] = 0
    front = np.array([seed_p]); g = 0
    while len(front):
        g += 1; fy, fx = np.divmod(front, Wh); cand = []
        for dy, dx in NB:
            yy, xx = fy + dy, fx + dx; ok = (yy >= 0) & (yy < Hh) & (xx >= 0) & (xx < Wh); cand.append(yy[ok] * Wh + xx[ok])
        cand = np.unique(np.concatenate(cand)); cand = cand[np.isnan(Hm[cand])]
        if not len(cand): break
        cy, cx = np.divmod(cand, Wh); acc = np.zeros(len(cand), np.float32); cnt = np.zeros(len(cand), np.float32)
        for dy, dx in NB:
            yy, xx = cy + dy, cx + dx; ok = (yy >= 0) & (yy < Hh) & (xx >= 0) & (xx < Wh)
            v = np.full(len(cand), np.nan, np.float32); v[ok] = Hm[yy[ok] * Wh + xx[ok]]
            f = np.isfinite(v); acc[f] += v[f]; cnt[f] += 1
        pred = acc / np.maximum(cnt, 1)
        d = np.abs(X[cand] - pred[:, None]); d[np.isnan(d)] = 1e9
        jj = d.argmin(1); dm = d[np.arange(len(cand)), jj]; ok = dm <= tol
        new = cand[ok]; Hm[new] = X[new, jj[ok]]; gen[new] = g; front = new
    return Hm.reshape(Hh, Wh), gen.reshape(Hh, Wh)


def prep_peel():
    out = CACHE / 'peel.npz'
    if out.exists(): return
    log('peel demo: slab +-48 around B_long_flat, crop around the study-2 seed')
    sy, sx, sk = F1_SEED; R = 640
    y0, y1, x0, x1 = sy - R, sy + R, sx - R, sx + R
    Q, N, valid = surface_from_tifxyz(BLONG, y0, y1, x0, x1)
    c = (sy - y0, sx - x0)
    if N[1][c] < 0: N = -N
    seed_xyz = Q[:, c[0], c[1]]
    st = render_slab(Q, N, valid, 48)
    yy, xx, kk = crossings(st, valid)
    log('crossings', len(yy))
    Hm, gen = peel_grow(yy, xx, kk, *valid.shape, (c[0], c[1], sk))
    log('face 1: px', int((gen >= 0).sum()), 'area mm2', round(float((gen >= 0).sum()) * 4 * 9.362e-3 ** 2, 1), 'generations', int(gen.max()))
    # texture of the grown face: CT 2 planes into the papyrus from the face, at stride 2
    Hf = Hm.copy(); kidx = np.clip(np.round(np.nan_to_num(Hf, nan=48) + 2).astype(int), 0, st.shape[0] - 1)
    ys, xs = np.meshgrid(np.arange(0, valid.shape[0], 2), np.arange(0, valid.shape[1], 2), indexing='ij')
    tex = st[kidx, ys, xs]; tex[gen < 0] = 0
    mesh_plane = st[48, ::2, ::2]
    rows = np.array([c[0] - 200, c[0], c[0] + 200])
    secs = st[:, rows, :]                                    # (97, 3, W) sections through the slab
    m = np.isin(yy, rows); cr = np.stack([yy[m], xx[m], kk[m]], 1).astype(np.float32)
    np.savez_compressed(out, secs=secs, rows=rows, cr=cr, Hm=Hm.astype(np.float16), gen=gen, tex=tex, mesh_plane=mesh_plane,
                        seed_px=np.array(c), seed_xyz=seed_xyz, crop=np.array([y0, y1, x0, x1]), ncross=len(yy))
    log('peel done', ctio.STATS)


# ---------------------------------------------------------------------------------------------------------------- sections
def prep_sections():
    out = CACHE / 'sections.npz'
    if out.exists(): return
    log('fold sections')
    P, step, meta = ctio.read_tifxyz(X5MESH); lab = x5_labels(P.shape[1:]); ok = np.all(np.isfinite(P), 0)
    P2, _, _ = ctio.read_tifxyz(W2MESH)
    Hs, Ws = 620, 1000                  # section image (voxels), 1 voxel per pixel
    rows = list(range(1380, 3241, 60))  # chart rows (px) through rows 2-4 of the sheet
    imgs, meta_s, trs = [], [], []
    u_prev = None
    for y in rows:
        i = y // 4; js = np.arange(240, 760)       # chart x 960..3040: flank, fold, start of the lower limb
        pts = P[:, i, js]; m = np.all(np.isfinite(pts), 0)
        if m.sum() < 50: continue
        pts = pts[:, m]; O = pts.mean(1)
        col = (P[:, i + 2, js] - P[:, i - 2, js])[:, m]; col = col[:, np.all(np.isfinite(col), 0)]
        n = col.mean(1); n /= np.linalg.norm(n)
        X = pts - O[:, None]; X -= np.outer(n, n @ X)
        w, V = np.linalg.eigh(X @ X.T); u = V[:, -1]
        if u_prev is None:
            # u from flank (left of chart) to lower limb (right of chart)
            if u @ (pts[:, -1] - pts[:, 0]) < 0: u = -u
        elif u @ u_prev < 0: u = -u
        u_prev = u; v = np.cross(n, u)
        # keep the same sense for v (towards the air above the lower limb) from section to section
        if len(meta_s) == 0:
            Nn = ctio.normals(P[:, i - 3:i + 4, js[-60]:js[-1] + 1])[:, 3].reshape(3, -1); nv = np.nanmean(Nn, 1)
            vsign = 1.0
        a = u @ X; b = v @ X
        ac, bc = 0.5 * (a.min() + a.max()), 0.5 * (b.min() + b.max())
        A = ac + (np.arange(Ws) - Ws / 2); Bv = bc + (np.arange(Hs) - Hs / 2)
        G = O[:, None, None] + u[:, None, None] * A[None, None, :] + v[:, None, None] * Bv[None, :, None]
        img = ctio.sample(G)
        ta, tb, tl = mesh_crossings(P, O, n, u, v, lab)
        wa, wb, _ = mesh_crossings(P2, O, n, u, v)
        keep = (np.abs(ta - ac) < Ws / 2) & (np.abs(tb - bc) < Hs / 2); keepw = (np.abs(wa - ac) < Ws / 2) & (np.abs(wb - bc) < Hs / 2)
        # the chart row of this section, as a curve in the image (where the row itself lies)
        ra, rb = u @ X, v @ X
        trs.append(dict(x=(ta[keep] - A[0]).astype(np.float32), y=(tb[keep] - Bv[0]).astype(np.float32), l=tl[keep],
                        wx=(wa[keepw] - A[0]).astype(np.float32), wy=(wb[keepw] - Bv[0]).astype(np.float32),
                        rx=(ra - A[0]).astype(np.float32), ry=(rb - Bv[0]).astype(np.float32)))
        imgs.append(np.clip(img + .5, 0, 255).astype('u1'))
        meta_s.append(np.r_[y, O, n, u, v])
        log('  section row', y, 'O', np.round(O).astype(int).tolist(), ctio.STATS)
    sv = dict(imgs=np.stack(imgs), meta=np.array(meta_s, np.float32))
    for k in trs[0]:
        sv['tr_' + k] = np.concatenate([t[k] for t in trs]); sv['tr_' + k + '_n'] = np.array([len(t[k]) for t in trs])
    np.savez_compressed(out, **sv)
    log('sections done', ctio.STATS)


# ---------------------------------------------------------------------------------------------------------------- flatten
def prep_flatten():
    out = CACHE / 'flatten.npz'
    if out.exists(): return
    log('flatten')
    P, step, meta = ctio.read_tifxyz(X5MESH); lab = x5_labels(P.shape[1:])
    ct = np.load(X5MAPS / 'XJ_CT_under_surface.npz')['array'].astype(np.float32)
    s = 2; Ps = P[:, ::s, ::s]; ok = np.all(np.isfinite(Ps), 0)
    ii, jj = np.nonzero(ok); cy = ii * s * 4; cx = jj * s * 4
    tex = ct[np.clip(cy, 0, ct.shape[0] - 1), np.clip(cx, 0, ct.shape[1] - 1)]
    Nn = ctio.normals(P, sigma=1.5)[:, ::s, ::s]
    np.savez_compressed(out, xyz=Ps[:, ok].T.astype(np.float32), chart=np.stack([cy, cx], 1).astype(np.float32), tex=np.nan_to_num(tex).astype(np.float16),
                        lab=lab[::s, ::s][ok], nrm=np.nan_to_num(Nn[:, ok].T).astype(np.float16))
    # CT under the surface of the window, full resolution, for the fibre close-ups
    y0, y1, x0, x1 = WIN
    np.savez_compressed(CACHE / 'ct_window.npz', ct=np.nan_to_num(ct[y0:y1, x0:x1]).astype(np.float16))
    log('flatten done')


# ---------------------------------------------------------------------------------------------------------------- stack + maps
def prep_stack():
    out = CACHE / 'stack.npz'
    if out.exists(): return
    log('stack: 17 planes on the X5 mesh, image window, half resolution')
    y0, y1, x0, x1 = WIN; s = 2
    P, step, meta = ctio.read_tifxyz(X5MESH); vm = np.all(np.isfinite(P), 0); Pm = np.nan_to_num(P, nan=-1)
    rc = np.meshgrid(np.arange(y0, y1, s, dtype='float32') / step, np.arange(x0, x1, s, dtype='float32') / step, indexing='ij')
    Q = np.stack([ndi.map_coordinates(v, rc, order=1, mode='nearest') for v in Pm])
    valid = ndi.map_coordinates(vm.astype('float32'), rc, order=1, mode='nearest') > .999
    # normals on the node grid, then interpolated
    Nn = ctio.normals(P, sigma=1.0); Nn = np.nan_to_num(Nn)
    N = np.stack([ndi.map_coordinates(v, rc, order=1, mode='nearest') for v in Nn]); N /= np.maximum(np.linalg.norm(N, axis=0), 1e-6)
    # orientation: index increasing into the papyrus (CT brighter on that side, on average)
    sub = (slice(None), slice(None, None, 8), slice(None, None, 8)); v8 = valid[::8, ::8]
    up = ctio.sample(np.where(v8, Q[sub] + 4 * N[sub], np.nan)); dn = ctio.sample(np.where(v8, Q[sub] - 4 * N[sub], np.nan))
    if up[v8].mean() < dn[v8].mean(): N = -N
    log('orientation: mean CT +4 / -4 =', round(float(max(up[v8].mean(), dn[v8].mean())), 1), round(float(min(up[v8].mean(), dn[v8].mean())), 1))
    st = render_slab(Q, -N, valid, 8)          # render_slab steps along -N: pass -N so that index increases along +N (papyrus)
    maps = {}
    # in the file names of the study, '_reverse' is the plane order of the submitted image and '_forward' the reversed-order
    # control (checked: fraction > 0.5 in the area 10.1 % vs 0.11 %, as in ADDITIONAL_INFO s. 5)
    for tag in ['XJ_rv3_o+00_reverse', 'XJ_rv3_o-02_reverse', 'XJ_rv3_o+02_reverse', 'XJ_rv3_o+00_reverse_r90', 'XJ_cons_rv3tta',
                'XJ_rv3_o+00_forward', 'XJ_cons_rv3tta_FORWARD', 'XJ_rv3_o+00_reverse_shuffle', 'XJ_CT_under_surface']:
        a = np.load(X5MAPS / (tag + '.npz'))['array'][y0:y1, x0:x1].astype(np.float32)
        maps[tag] = np.nan_to_num(a, nan=-1).astype(np.float16)
    np.savez_compressed(out, stack=st, valid=valid, **{'map_' + k: v for k, v in maps.items()})
    log('stack done', ctio.STATS)


if __name__ == '__main__':
    todo = sys.argv[1:] or ['overview', 'peel', 'sections', 'flatten', 'stack']
    for t in todo: globals()['prep_' + t]()
    log('PREP_DONE', todo)
