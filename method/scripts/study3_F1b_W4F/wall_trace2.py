"""wall_trace2.py OUT.npz v,v,... : section tracer of wall_trace.py run on slices of the resampled volume FV (no CT loading); for each requested
v, tries the neighbouring slices and several exposed starting points on the F1 trace, keeps the longest well-supported trace."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flib import *
from scipy import ndimage as ndi
T_ = '/dev/shm/pommeret_fable0358_3/'; FV = np.load(T_ + 'FV.npy', mmap_mode='r'); fr = np.load(T_ + 'FV_frame.npz'); s0, t0, v0 = float(fr['s0']), float(fr['t0']), int(fr['v0'])
p0, d, n, c = (fr[k].astype(np.float64) for k in ('p0', 'd', 'n', 'c'))
Q = np.load(T_ + 'F1_Q.npy', mmap_mode='r'); Sup = np.load(T_ + 'F1b_geom.npz')['support']
ys, xs = np.nonzero(Sup[::2, ::2]); ys *= 2; xs *= 2; rel = np.asarray(Q)[:, ys, xs].astype(np.float64) - p0[:, None]; fs = d @ rel; ft = -(n @ rel); fv = c @ rel
def trace(G, start, tang, maxlen=1650, Tm=100.0, maxmiss=60):
    pos = np.array(start, np.float64); tg = np.array(tang, np.float64); pts = [(pos[0], pos[1], 1)]; miss = 0; ks = np.arange(-3.0, 3.01, 0.25); hist = [pos.copy()]
    for it in range(maxlen):
        an = np.array([tg[1], -tg[0]]); pred = pos + tg; xs_ = pred[0] + ks * an[0]; ys_ = pred[1] + ks * an[1]
        if xs_.min() < 2 or ys_.min() < 2 or xs_.max() > G.shape[1] - 3 or ys_.max() > G.shape[0] - 3: break
        pr = ndi.map_coordinates(G, [ys_, xs_], order=1, prefilter=False)
        cr = np.nonzero((pr[:-3] >= Tm) & (pr[1:-2] < Tm) & (pr[3:] < 95))[0]
        off = None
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
res = {}
for vt in map(int, sys.argv[2].split(',')):
    best = None
    for dv in (0, -8, 8, -16, 16, -24, 24, -40, 40):
        v = vt + dv; i = v - v0
        if i < 0 or i >= FV.shape[0]: continue
        G = gb(np.asarray(FV[i]).astype(np.float32), 1.0); m = np.abs(fv - v) < 1.5; a = fs[m]; b = ft[m]
        for sc_ in range(-200, 320, 20):
            k = (a > sc_ - 10) & (a < sc_ + 10)
            if k.sum() < 4: continue
            tm = float(np.median(b[k])); xi = int(sc_ - s0); yi = int(round(tm - t0))
            if yi < 8 or yi > G.shape[0] - 8: continue
            col = G[yi - 6:yi + 6, xi]
            if not (col[:3].max() < 88 and col[-4:].min() > 105): continue
            j = np.nonzero((col[:-1] < 100) & (col[1:] >= 100))[0]
            if not len(j): continue
            k2 = (a > sc_ - 40) & (a < sc_ + 40); sl_ = np.polyfit(a[k2], b[k2], 1)[0] if k2.sum() > 10 else 0.0; tg0 = np.array([1.0, sl_]); tg0 /= np.linalg.norm(tg0)
            pts = trace(G, (float(xi), float(yi - 6 + j[0] + .5)), tg0)
            last = np.nonzero(pts[:, 2] > 0)[0][-1]; pts = pts[:last + 1]; L = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum(); score = L * pts[:, 2].mean() - 0.5 * sc_
            if best is None or score > best[0]: best = (score, v, sc_, pts, L)
    if best is None: print('v', vt, 'no start'); continue
    _, v, sc_, pts, L = best; print(f'v target {vt}: best at v {v}, start s {sc_}, length {L:.0f}, found {pts[:, 2].mean():.2f}, end (s,t) ({pts[-1, 0] + s0:.0f},{pts[-1, 1] + t0:.0f})', flush=True)
    res[f'c{v:+05d}'] = pts
    im = cv2.cvtColor(n8(np.asarray(FV[v - v0]), 40, 200), cv2.COLOR_GRAY2BGR); m = np.abs(fv - v) < 1.5
    for x_, y_ in zip(fs[m] - s0, ft[m] - t0):
        if 0 <= x_ < im.shape[1] - 1 and 0 <= y_ < im.shape[0] - 1: im[int(round(y_)), int(round(x_))] = (0, 255, 0)
    for x_, y_, f in pts: cv2.circle(im, (int(round(x_)), int(round(y_))), 1, (0, 0, 255) if f else (0, 200, 255), -1)
    cv2.imwrite(T_ + f'wt2_v{vt:+05d}.png', im)
np.savez(sys.argv[1], p0=p0, d=d, n=n, c=c, s0=s0, t0=t0, **res)
