"""wall_trace.py OUT_PREFIX coff,coff,... [s0,s1=-150,700] [t0,t1=-1400,260] : in parallel native sections (plane spanned by the row direction d
and the normal n of F1 at chart point (1700, 900), shifted by coff voxels along c = d x n), follow the air->papyrus interface of the F1 lamella
from its known flat part, through the left fold and up the 'wall'. CT only. Marching tracker: 1-px steps along the tangent, interface searched
within +-2.5 px along the normal (air side = left of the direction of travel), coasting through short contacts."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flib import *
from scipy import ndimage as ndi
from ct import load
T = '/dev/shm/pommeret_fable0358_3/'; Q = np.load(T + 'F1_Q.npy', mmap_mode='r'); g = np.load(T + 'F1b_geom.npz'); N = g['N'].astype(np.float32); S = g['support']
out = sys.argv[1]; coffs = list(map(float, sys.argv[2].split(','))); s0, s1 = map(int, (sys.argv[3] if len(sys.argv) > 3 else '-150,700').split(',')); t0, t1 = map(int, (sys.argv[4] if len(sys.argv) > 4 else '-1400,260').split(','))
yy, xf = 1700, 900
p0 = np.asarray(Q[:, yy, xf]).astype(np.float64); d = np.asarray(Q[:, yy, xf - 300]) - np.asarray(Q[:, yy, xf + 300]); d = d / np.linalg.norm(d)
n = N[:, yy - 20:yy + 20, xf - 20:xf + 20].reshape(3, -1).mean(1).astype(np.float64); n -= d * (n @ d); n /= np.linalg.norm(n); c = np.cross(d, n)
# all F1 support points in the frame (s, t, v)
ys, xs = np.nonzero(S[::3, ::3]); ys = ys * 3; xs = xs * 3; rel = np.asarray(Q)[:, ys, xs].astype(np.float64) - p0[:, None]; fs = d @ rel; ft = -(n @ rel); fv = c @ rel
print('frame p0', p0.round(1), 'd', d.round(3), 'n', n.round(3), 'c', c.round(3)); print('F1 rows -> v: ', {y: round(float(c @ (np.asarray(Q[:, y, 900]) - p0))) for y in (1000, 1300, 1700, 2380, 3000, 3300)}, flush=True)
def section(coff):
    s = np.arange(s0, s1, dtype=np.float64); t = np.arange(t0, t1, dtype=np.float64); pc = p0 + coff * c
    pts = pc[:, None, None] + d[:, None, None] * s[None, None, :] + n[:, None, None] * (-t)[None, :, None]; img = np.zeros((len(t), len(s)), np.float32); B = 450
    for i0 in range(0, len(t), B):
        for j0 in range(0, len(s), B):
            pp = pts[:, i0:i0 + B, j0:j0 + B]; l = np.maximum(np.floor(pp.min((1, 2)) - 2).astype(int), 0); h = np.ceil(pp.max((1, 2)) + 3).astype(int)
            img[i0:i0 + B, j0:j0 + B] = ndi.map_coordinates(load(l, h, quiet=True), pp - l[:, None, None], order=1, mode='constant', cval=0, prefilter=False)
    return img
def trace(G, start, tang, maxlen=1700, Tm=100.0):
    """G smoothed section (rows = t - t0, cols = s - s0). start (x, y) float; tang unit (dx, dy). Returns list of (x, y, found)."""
    pos = np.array(start, np.float64); tg = np.array(tang, np.float64); pts = [(pos[0], pos[1], 1)]; miss = 0; ks = np.arange(-3.0, 3.01, 0.25); hist = [pos.copy()]
    for it in range(maxlen):
        an = np.array([tg[1], -tg[0]])                       # air side
        pred = pos + tg; xs_ = pred[0] + ks * an[0]; ys_ = pred[1] + ks * an[1]
        if xs_.min() < 2 or ys_.min() < 2 or xs_.max() > G.shape[1] - 3 or ys_.max() > G.shape[0] - 3: break
        pr = ndi.map_coordinates(G, [ys_, xs_], order=1, prefilter=False)
        # interface: papyrus (>= Tm) at k, air (< Tm) at k+1, and still air two samples further (0.5 px)
        cr = np.nonzero((pr[:-3] >= Tm) & (pr[1:-2] < Tm) & (pr[3:] < 95))[0]
        if len(cr):
            kk = ks[cr] + 0.25 * (pr[cr] - Tm) / np.maximum(pr[cr] - pr[cr + 1], 1e-3); j = np.argmin(np.abs(kk)); off = kk[j]
        else: off = None
        if off is not None and abs(off) <= 2.5:
            pos = pred + 0.6 * off * an; miss = 0; f = 1
        else:
            pos = pred; miss += 1; f = 0
        pts.append((pos[0], pos[1], f)); hist.append(pos.copy())
        if len(hist) > 14:
            v = hist[-1] - hist[-13]; nv = np.linalg.norm(v)
            if nv > 1e-6: tg = 0.7 * tg + 0.3 * v / nv; tg /= np.linalg.norm(tg)
        if miss > 40: break
    return np.array(pts)
res = {}; f1tr = {}
for coff in coffs:
    img = section(coff); G = gb(img, 1.0)
    m = np.abs(fv - coff) < 2.0; a = fs[m]; b = ft[m]; o = np.argsort(a); a = a[o]; b = b[o]
    # start on the flat part: median of the F1 trace around s = -60
    st = None
    for sc_ in range(-100, 300, 10):   # start range that gave the complete v = 0 trace (wt_traces.npz)
        k = (a > sc_ - 12) & (a < sc_ + 12)
        if k.sum() < 4: continue
        tm = float(np.median(b[k])); xi = sc_ - s0; yi = int(round(tm - t0)); col = G[yi - 6:yi + 6, xi]
        if col[:3].max() < 88 and col[-4:].min() > 105:
            j = np.nonzero((col[:-1] < 100) & (col[1:] >= 100))[0]
            if len(j): st = (float(xi), float(yi - 6 + j[0] + 0.5)); k2 = (a > sc_ - 40) & (a < sc_ + 40); sl_ = np.polyfit(a[k2], b[k2], 1)[0] if k2.sum() > 10 else 0.0; break
    if st is None: print('coff', coff, 'no clean exposed start on the F1 trace'); continue
    tg0 = np.array([1.0, sl_]); tg0 /= np.linalg.norm(tg0); pts = trace(G, st, tg0)
    L = np.r_[0, np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))]
    print(f'coff {coff:+.0f}: start t {st[1] + t0:.1f}; traced {len(pts)} steps, arc length {L[-1]:.0f} px, found fraction {pts[:, 2].mean():.2f}, end (s,t) = ({pts[-1, 0] + s0:.0f},{pts[-1, 1] + t0:.0f})', flush=True)
    im = cv2.cvtColor(n8(img, 40, 200), cv2.COLOR_GRAY2BGR)
    for x_, y_ in zip(a - s0, b - t0):
        if 0 <= x_ < im.shape[1] - 1 and 0 <= y_ < im.shape[0] - 1: im[int(round(y_)), int(round(x_))] = (0, 255, 0)
    for x_, y_, f in pts: cv2.circle(im, (int(round(x_)), int(round(y_))), 1, (0, 0, 255) if f else (0, 200, 255), -1)
    cv2.imwrite(f'{out}_c{coff:+05.0f}.png', im); res[coff] = pts; f1tr[coff] = np.stack([a - s0, b - t0], 1)
np.savez(out + '_traces.npz', p0=p0, d=d, n=n, c=c, s0=s0, t0=t0, **{f'c{k:+05.0f}': v for k, v in res.items()}, **{f'f{k:+05.0f}': v for k, v in f1tr.items()})
from ct import STATS; print('done', STATS)
