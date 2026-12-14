"""trace2d.py : section-plane tracer of the written face of one lamella (CT only, no ink information).
A section is the plane (tr, n) at offset c along tc of a local frame. The face is followed leftwards from an anchor on the measured
W2 interface: (1) snapped to the papyrus->air falling edge on the air side when it exists (handles tight hinges), (2) else to the dark
seam between two lamellae in contact, (3) else along the lamella orientation (structure tensor)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from vol import Vol
KG = '/workdir/pommeret/ink0306/prix_out/fable0358_gauche/keep/'
_vols = None
def vols():
    global _vols
    if _vols is None:
        _vols = [Vol(p) for p in [KG + 'volU.npy', KG + 'volD.npy', 'keep/volE.npy', 'keep/volF.npy'] if os.path.exists(p.replace('.npy', '_origin.npy'))]
    return _vols
def sample(pts, order=1):
    out = np.zeros(pts.shape[:-1], np.float32); done = np.zeros(pts.shape[:-1], bool)
    for V in vols():
        m = ~done & np.all((pts >= V.o + 1) & (pts < V.o + np.array(V.a.shape) - 2), axis=-1)
        if m.any(): out[m] = V.sample(pts[m], order=order); done |= m
    return out, done
class Section:
    def __init__(self, frame, c, box):
        """frame: dict o,tr,tc,n (zyx) ; box = (A0, A1, B0, B1) in voxels ; image index [b - B0, a - A0]"""
        self.f = frame; self.c = c; self.A0, self.A1, self.B0, self.B1 = box
        aa, bb = np.meshgrid(np.arange(self.A0, self.A1 + 1, dtype=np.float32), np.arange(self.B0, self.B1 + 1, dtype=np.float32), indexing='xy')
        self.oo = frame['o'] + c * frame['tc']
        self.im, self.inside = sample(self.oo[None, None] + aa[..., None] * frame['tr'][None, None] + bb[..., None] * frame['n'][None, None])
        self.gs = ndi.gaussian_filter(self.im, 1.0)
        g2 = ndi.gaussian_filter(self.im, 1.5); gy = ndi.sobel(g2, 0) / 8; gx = ndi.sobel(g2, 1) / 8
        self.Jxx = ndi.gaussian_filter(gx * gx, 4); self.Jxy = ndi.gaussian_filter(gx * gy, 4); self.Jyy = ndi.gaussian_filter(gy * gy, 4)
    def val(self, a, b, arr=None):
        arr = self.gs if arr is None else arr
        return ndi.map_coordinates(arr, [np.atleast_1d(b) - self.B0, np.atleast_1d(a) - self.A0], order=1, mode='nearest')
    def tang(self, p, dprev):
        jxx = self.val(p[0], p[1], self.Jxx)[0]; jxy = self.val(p[0], p[1], self.Jxy)[0]; jyy = self.val(p[0], p[1], self.Jyy)[0]
        th = 0.5 * np.arctan2(2 * jxy, jxx - jyy); t = np.array([-np.sin(th), np.cos(th)])       # (a, b) direction of least gradient
        coh = np.hypot(jxx - jyy, 2 * jxy) / max(jxx + jyy, 1e-6)
        return (t if t @ dprev >= 0 else -t), coh
    def to3d(self, line):
        return self.oo[None] + line[:, :1] * self.f['tr'][None] + line[:, 1:2] * self.f['n'][None]
TS = np.arange(-3.0, 3.01, 0.25)
def trace(S, p0, d0, air=+1.0, nsteps=2500, maxfree=220, T=100.0, Tair=92.0, kdir=6, seam=True, guide=None, gw=0.0):
    """p0 (a,b), d0 unit (a,b) direction of travel, air = sign such that the air-side normal is air * rot90(d) (rot90(d) = (-d_b, d_a)).
    Returns line (n,2), flag (n,) : 2 = air edge, 1 = seam, 0 = free ; stop reason."""
    p = np.array(p0, np.float64); d = np.array(d0, np.float64); d /= np.linalg.norm(d)
    line = [p.copy()]; flag = [2]; dirs = [d.copy()] * kdir; free = 0; why = 'steps'
    for k in range(nsteps):
        dp = np.mean(dirs[-kdir:], axis=0); dp /= max(np.linalg.norm(dp), 1e-9)
        new = p + dp
        if not (S.A0 + 6 < new[0] < S.A1 - 6 and S.B0 + 6 < new[1] < S.B1 - 6): why = 'box'; break
        if not S.inside[int(round(new[1] - S.B0)), int(round(new[0] - S.A0))]: why = 'volume'; break
        nu = air * np.array([-dp[1], dp[0]])
        pr = S.val(new[0] + TS * nu[0], new[1] + TS * nu[1])
        sn = 0; shift = 0.0
        # (1) falling edge papyrus -> air along +nu, with >= 1.5 voxel of air behind it
        c = np.nonzero((pr[:-1] >= T) & (pr[1:] < T))[0]
        best = None
        for j in c:
            tt = TS[j] + 0.25 * (pr[j] - T) / max(pr[j] - pr[j + 1], 1e-3)
            j2 = min(j + 6, len(pr) - 1)
            if pr[j2] < Tair and abs(tt) <= 2.0 and (best is None or abs(tt) < abs(best)): best = tt
        if best is not None: shift = float(np.clip(best, -1.0, 1.0)); sn = 2
        elif seam:
            # (2) dark seam: local minimum along nu, at least 5 grey levels below both shoulders 2 voxels away ; the face is its -nu flank
            m = np.nonzero((pr[1:-1] < pr[:-2]) & (pr[1:-1] <= pr[2:]))[0] + 1; bestm = None
            for j in m:
                lo = pr[max(j - 8, 0)]; hi = pr[min(j + 8, len(pr) - 1)]
                if pr[j] < min(lo, hi) - 5 and abs(TS[j] - 1.0) <= 1.5 and (bestm is None or abs(TS[j] - 1.0) < abs(bestm - 1.0)): bestm = TS[j]
            if bestm is not None: shift = float(np.clip(bestm - 1.0, -0.6, 0.6)); sn = 1
        new = new + shift * nu
        if sn == 0:
            t_o, coh = S.tang(new, dp); dn = 0.6 * dp + 0.4 * t_o
            if guide is not None and gw > 0: dn = dn + gw * guide(new, dp)
            dn /= max(np.linalg.norm(dn), 1e-9); new = p + dn; free += 1
            if free > maxfree: why = 'free'; break
        else:
            free = 0
        step = new - p; nrm = np.linalg.norm(step)
        if nrm < 0.2: why = 'stall'; break
        dirs.append(step / nrm); p = new; line.append(p.copy()); flag.append(sn)
    return np.array(line), np.array(flag, np.uint8), why

# ---------------------------------------------------------------------------------------------------------------------------
# v2 : true iso-contour following (robust at corners and tight hinges) + bridging across contacts
from skimage import measure
from scipy.spatial import cKDTree
def rot90(d): return np.array([-d[1], d[0]])
class Contours:
    def __init__(self, S, T=100.0, Tair=92.0, minlen=12):
        self.S = S; cs = measure.find_contours(S.gs, T); self.C = []; self.sig = []; allp = []; cid = []; idx = []
        for c in cs:
            if len(c) < minlen: continue
            p = np.c_[c[:, 1] + S.A0, c[:, 0] + S.B0]                     # (a, b)
            t = np.gradient(p, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); nr = np.c_[-t[:, 1], t[:, 0]]
            lo = S.val(p[:, 0] + 1.5 * nr[:, 0], p[:, 1] + 1.5 * nr[:, 1]); hi = S.val(p[:, 0] - 1.5 * nr[:, 0], p[:, 1] - 1.5 * nr[:, 1])
            sg = 1.0 if np.median(lo - hi) < 0 else -1.0                 # air normal = sg * rot90(t)
            deep = S.val(p[:, 0] + sg * 1.5 * nr[:, 0], p[:, 1] + sg * 1.5 * nr[:, 1]) < Tair
            k = len(self.C); self.C.append((p, t, deep)); self.sig.append(sg); allp.append(p); cid.append(np.full(len(p), k)); idx.append(np.arange(len(p)))
        self.P = np.concatenate(allp); self.cid = np.concatenate(cid); self.idx = np.concatenate(idx); self.tree = cKDTree(self.P)
    def near(self, p, d, air, r=2.0, need_deep=True):
        """nearest contour vertex within r whose travel direction (air kept on side air*rot90(d)) agrees with d."""
        js = self.tree.query_ball_point(p, r); best = None
        for j in js:
            k = self.cid[j]; i = self.idx[j]; pk, tk, deep = self.C[k]; dr = air * self.sig[k]
            if (dr * tk[i]) @ d < 0.4: continue
            if need_deep and not deep[i]: continue
            dist = np.linalg.norm(self.P[j] - p)
            if best is None or dist < best[0]: best = (dist, k, i, dr)
        return best
def trace2(S, CT, p0, d0, air=-1.0, maxlen=2600, maxfree=160, cusp_cos=-0.6, verbose=False):
    """returns line (n,2) at ~unit spacing, flag (2 = on air contour, 0 = bridge), list of events."""
    p = np.array(p0, float); d = np.array(d0, float); d /= np.linalg.norm(d); line = [p.copy()]; flag = [2]; ev = []; free = 0; L = 0.0; mode = 'bridge'; cur = None; nfree_since = 99
    def longdir(n0=6, n1=18):
        if len(line) < n0 + 2: return d
        a = np.array(line[-min(len(line), n1)]); b = np.array(line[-n0]); v = b - a; nv = np.linalg.norm(v); return v / nv if nv > 1e-6 else d
    it = 0
    while L < maxlen and it < 40000:
        it += 1
        if mode == 'bridge':
            hit = CT.near(p, d, air, r=2.0) if nfree_since >= 3 else None
            if hit is not None:
                _, k, i, dr = hit; mode = 'contour'; cur = [k, i, dr]; ev.append(('snap', len(line), k)); free = 0; walked = 0.0; start_len = len(line); continue
            t_o, coh = S.tang(p, d); dn = 0.65 * d + 0.35 * t_o; dn /= np.linalg.norm(dn); new = p + dn
            # seam snapping: dark line along the air normal within +-1.5 voxel
            nu = air * rot90(dn); pr = S.val(new[0] + TS * nu[0], new[1] + TS * nu[1]); m = np.nonzero((pr[1:-1] < pr[:-2]) & (pr[1:-1] <= pr[2:]))[0] + 1; bm = None
            for j in m:
                if pr[j] < min(pr[max(j - 8, 0)], pr[min(j + 8, len(pr) - 1)]) - 5 and abs(TS[j] - 1.0) <= 1.5 and (bm is None or abs(TS[j] - 1.0) < abs(bm - 1.0)): bm = TS[j]
            fl = 0
            if bm is not None: new = new + float(np.clip(bm - 1.0, -0.5, 0.5)) * nu; fl = 1
            if not (S.A0 + 6 < new[0] < S.A1 - 6 and S.B0 + 6 < new[1] < S.B1 - 6): ev.append(('box', len(line))); break
            if not S.inside[int(round(new[1] - S.B0)), int(round(new[0] - S.A0))]: ev.append(('volume', len(line))); break
            st = new - p; d = st / np.linalg.norm(st); L += np.linalg.norm(st); p = new; line.append(p.copy()); flag.append(fl); free += 1; nfree_since += 1
            if free > maxfree: ev.append(('free', len(line))); break
        else:
            k, i, dr = cur; pk, tk, deep = CT.C[k]; i2 = i + int(dr)
            closed = np.linalg.norm(pk[0] - pk[-1]) < 1.5
            if i2 < 0 or i2 >= len(pk):
                if closed: i2 %= len(pk)
                else: ev.append(('contour_end', len(line))); mode = 'bridge'; d = longdir(); nfree_since = 0; continue
            new = pk[i2]; st = new - p; ns = np.linalg.norm(st)
            if not (S.A0 + 6 < new[0] < S.A1 - 6 and S.B0 + 6 < new[1] < S.B1 - 6): ev.append(('box', len(line))); break
            cur[1] = i2
            if ns < 1e-6: continue
            L += ns; walked += ns; p = new.copy(); line.append(p.copy()); flag.append(2 if deep[i2] else 1)
            # cusp test: direction over the last ~3 voxels vs direction 8..16 voxels back
            n = len(line)
            if n - start_len >= 6:
                dn = np.array(line[-1]) - np.array(line[-4]); dn /= max(np.linalg.norm(dn), 1e-9)
                j1 = max(start_len - 6, 0, n - 22); j0 = max(start_len - 14, 0, n - 30)
                j1 = min(j1, n - 10) if n - 10 > 0 else 0; j0 = min(j0, j1 - 4) if j1 - 4 > 0 else 0
                db = np.array(line[j1]) - np.array(line[j0]); nb = np.linalg.norm(db)
                if nb > 1e-6:
                    db /= nb
                    if dn @ db < cusp_cos:
                        # cut back to the point of the recent path that is farthest along db (the cusp tip)
                        seg = np.array(line[max(start_len, n - 26):]); proj = seg @ db; jt = int(np.argmax(proj)); cut = max(start_len, n - 26) + jt + 1
                        del line[cut:]; del flag[cut:]; p = np.array(line[-1]); d = db; mode = 'bridge'; nfree_since = 0; free = 0; ev.append(('cusp', len(line))); continue
            d = (np.array(line[-1]) - np.array(line[max(len(line) - 4, 0)])); nd = np.linalg.norm(d); d = d / nd if nd > 1e-6 else tk[i2] * dr
            if walked > 4000: ev.append(('loop', len(line))); break
    line = np.array(line); flag = np.array(flag, np.uint8)
    return line, flag, ev
