"""trace_all.py OUT.npz [vstep=4] [workers=8] : independent section traces of the F1 lamella (flat part -> left fold -> wall) in every vstep-th
slice of the resampled volume FV, each from several exposed starting points on the F1 chart; keeps the best trace per slice and anchors its
arc length on the F1 chart abscissa (u = 900 - x_F1 on matched points). CT only."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from scipy import ndimage as ndi
T_ = '/dev/shm/pommeret_fable0358_3/'
out = sys.argv[1]; vstep = int(sys.argv[2]) if len(sys.argv) > 2 else 4; nw = int(sys.argv[3]) if len(sys.argv) > 3 else 8
fr = np.load(T_ + 'FV_frame.npz'); s0, t0, v0 = float(fr['s0']), float(fr['t0']), int(fr['v0']); p0, d, n, c = (fr[k].astype(np.float64) for k in ('p0', 'd', 'n', 'c'))
def init():
    global FV, fs, ft, fv, fx, cv2
    import cv2
    cv2.setNumThreads(1)
    FV = np.load(T_ + 'FV.npy', mmap_mode='r'); Q = np.load(T_ + 'F1_Q.npy', mmap_mode='r'); Sup = np.load(T_ + 'F1_support.npy')
    ys, xs = np.nonzero(Sup[::2, ::2]); ys = ys * 2; xs = xs * 2; rel = np.asarray(Q)[:, ys, xs].astype(np.float64) - p0[:, None]; fs = d @ rel; ft = -(n @ rel); fv = c @ rel; fx = xs.astype(np.float64)
def trace(G, start, tang, maxlen=1700, Tm=100.0, maxmiss=60):
    pos = np.array(start, np.float64); tg = np.array(tang, np.float64); pts = [(pos[0], pos[1], 1)]; miss = 0; ks = np.arange(-3.0, 3.01, 0.25); hist = [pos.copy()]
    for it in range(maxlen):
        an = np.array([tg[1], -tg[0]]); pred = pos + tg; xs_ = pred[0] + ks * an[0]; ys_ = pred[1] + ks * an[1]
        if xs_.min() < 2 or ys_.min() < 2 or xs_.max() > G.shape[1] - 3 or ys_.max() > G.shape[0] - 3: break
        pr = ndi.map_coordinates(G, [ys_, xs_], order=1, prefilter=False)
        cr = np.nonzero((pr[:-3] >= Tm) & (pr[1:-2] < Tm) & (pr[3:] < 95))[0]; off = None
        if len(cr):
            kk = ks[cr] + 0.25 * (pr[cr] - Tm) / np.maximum(pr[cr] - pr[cr + 1], 1e-3); off = kk[np.argmin(np.abs(kk))]
        if off is not None and abs(off) <= 2.5: pos = pred + 0.6 * off * an; miss = 0; f = 1
        else: pos = pred; miss += 1; f = 0
        pts.append((pos[0], pos[1], f)); hist.append(pos.copy())
        if len(hist) > 14:
            v = hist[-1] - hist[-13]; nv = np.linalg.norm(v)
            if nv > 1e-6: tg = 0.7 * tg + 0.3 * v / nv; tg /= np.linalg.norm(tg)
        if miss > maxmiss: break
    return np.array(pts)
def work(v):
    i = v - v0; G = cv2.GaussianBlur(np.asarray(FV[i]).astype(np.float32), (0, 0), 1.0); m = np.abs(fv - v) < 1.5; a = fs[m]; b = ft[m]; xf = fx[m]; best = None
    for sc_ in range(-200, 330, 30):
        k = (a > sc_ - 10) & (a < sc_ + 10)
        if k.sum() < 4: continue
        tm = float(np.median(b[k])); xi = int(sc_ - s0); yi = int(round(tm - t0))
        if yi < 8 or yi > G.shape[0] - 8 or xi < 2 or xi > G.shape[1] - 3: continue
        col = G[yi - 6:yi + 6, xi]
        if not (col[:3].max() < 88 and col[-4:].min() > 105): continue
        j = np.nonzero((col[:-1] < 100) & (col[1:] >= 100))[0]
        if not len(j): continue
        k2 = (a > sc_ - 40) & (a < sc_ + 40); sl_ = np.polyfit(a[k2], b[k2], 1)[0] if k2.sum() > 10 else 0.0; tg0 = np.array([1.0, sl_]); tg0 /= np.linalg.norm(tg0)
        pts = trace(G, (float(xi), float(yi - 6 + j[0] + .5)), tg0); last = np.nonzero(pts[:, 2] > 0)[0][-1]; pts = pts[:last + 1]
        L = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum(); score = L * pts[:, 2].mean()
        if best is None or score > best[0]: best = (score, pts, L)
    if best is None: return v, None, None
    pts = best[1].copy(); pts[:, 0] += s0; pts[:, 1] += t0
    # anchor arc length on the F1 abscissa: nearest F1 point of this slice for every 5th trace point
    L = np.r_[0, np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))]; off = []
    if len(a):
        for q in range(0, len(pts), 5):
            dd = np.hypot(a - pts[q, 0], b - pts[q, 1]); j = dd.argmin()
            if dd[j] < 2.0 and xf[j] > 420: off.append((900.0 - xf[j]) - L[q])
    anchor = float(np.median(off)) if len(off) >= 8 else np.nan
    return v, pts.astype(np.float32), np.array([anchor, len(off), best[2], pts[:, 2].mean()])
if __name__ == '__main__':
    FVs = np.load(T_ + 'FV.npy', mmap_mode='r').shape; vs = list(range(v0 + 2, v0 + FVs[0] - 2, vstep)); res = {}; meta = {}
    with Pool(nw, initializer=init) as pool:
        for k, (v, pts, mt) in enumerate(pool.imap_unordered(work, vs, chunksize=4)):
            if pts is not None: res[f'c{v:+05d}'] = pts; meta[f'm{v:+05d}'] = mt
            if k % 50 == 0: print('done', k, '/', len(vs), flush=True)
    np.savez_compressed(out, p0=p0, d=d, n=n, c=c, **res, **meta); print('TRACE_ALL_DONE sections with a trace', len(res), 'of', len(vs))
    Ls = np.array([meta[k][2] for k in meta]); an = np.array([meta[k][0] for k in meta]); print('length q10/50/90', np.percentile(Ls, [10, 50, 90]).round(0), 'anchored', int(np.isfinite(an).sum()))
