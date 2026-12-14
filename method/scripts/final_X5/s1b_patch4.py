"""s1b_patch4.py [STATE=RB12] : the same model as s1_patch.py for the bottom of the fold at row 4 (c = 380..900), where the foot of the flank and the lower limb of X3
do not touch (40 to 150 voxels apart): there the cubic arc is replaced by a STREAMLINE OF THE LAYER ORIENTATION of the CT (2-D structure tensor in the plane (a, b)),
started at the foot of the flank and followed to where the lower limb begins; the end of the streamline is brought onto the lower limb by a shear that grows linearly
along it, and the mismatch before the shear is recorded (it measures whether the flank and the lower limb are the same layer).  Label 6 = guided by the layer orientation.
rising limb : flank state of fable0358_flanc (a = A(c, b), air faces and joints), smooth-filled as a 2-D field (patches.py of fable0358_flanc);
floor       : lower limb of X3 (chart of W5), pixels whose normal is the floor normal, as a 2-D height field b = B(c, a), smooth-filled;
junction    : foot of the flank and nearest floor point, both smoothed along c; cubic Hermite arc between them when they do not touch.
Each section is sampled at unit arc length, s = 0 at the foot of the flank (s > 0 up the flank, s < 0 along the floor), then lightly smoothed along c.
Because the two fields and the junction line are smooth in c, the grid (c, s) does not tremble from one section to the next.
Output keep/patch.npz : a(c, s), b(c, s), label (1 floor measured, 2 floor not measured, 3 flank air, 4 flank joint, 5 flank filled, 0 arc), box.  CT geometry only."""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
PO = '/workdir/pommeret/ink0306/prix_out/'; K = '/dev/shm/pommeret_fable0358_x5/keep/'
STATE = sys.argv[1] if len(sys.argv) > 1 else 'RB12'; CLO, CHI, SFL, SRI = 380, 1010, 320, 420
def nconv(h, m, sig):
    a_ = ndi.gaussian_filter(np.where(m, h, 0).astype(np.float32), sig); b_ = ndi.gaussian_filter(m.astype(np.float32), sig); return a_ / np.maximum(b_, 1e-6), b_
def smoothfill(A, S):
    hm = np.where(S, ndi.median_filter(np.where(S, A, 0), 3), np.nan); hm = np.where(S & (np.abs(hm - A) < 2), hm, A)
    h4, w4 = nconv(hm, S, 4.0); h16, w16 = nconv(hm, S, 16.0); h48, w48 = nconv(hm, S, 48.0)
    hs = np.where(w4 > 0.3, h4, np.where(w16 > 0.05, h16, h48)); hs2 = ndi.gaussian_filter(hs, 3.0); return np.where(w4 > 0.6, hs, hs2).astype(np.float32)
def medfill(v, w=21, sig=3.0):
    x = np.arange(len(v)); ok = np.isfinite(v); v2 = np.interp(x, x[ok], v[ok]); return ndi.gaussian_filter1d(ndi.median_filter(v2, w, mode='nearest'), sig, mode='nearest')
# ---------------- flank
st = np.load(PO + 'fable0358_flanc/keep/%s.npz' % STATE); c0, c1, b0, b1 = map(int, st['grid']); r0, r1 = CLO - 80 - c0, CHI + 80 - c0; BMAX = 1000
A = st['A'][r0:r1, :BMAX - b0].astype(np.float32); S = st['S'][r0:r1, :BMAX - b0]; cls = st['cls'][r0:r1, :BMAX - b0]; fc0 = CLO - 80
hs = smoothfill(A, S); Hf, Wf = hs.shape; bb = np.arange(b0, BMAX)
Sc = ndi.binary_closing(S, iterations=4); lab, nl = ndi.label(Sc); sz = ndi.sum(Sc, lab, range(1, nl + 1)); big = np.isin(lab, 1 + np.nonzero(sz > 20000)[0]) & S
# ---------------- floor: X3 pixels of the W5 chart whose normal is the floor normal
f = np.load(PO + 'fable0358_avantbeta/keep/FV_frame.npz'); o, tr, tc, n = [f[k].astype(np.float64) for k in ('o', 'tr', 'tc', 'n')]
Q = np.load(K + 'X3_Q.npy', mmap_mode='r'); L3 = np.load(K + 'X3_lab.npz'); mv = np.load(K + 'X3_meshvalid.npy'); abc = np.load(K + 'X3_abc.npy', mmap_mode='r')
win = (slice(2300, 3800), slice(1300, 3500)); q = np.asarray(Q[(slice(None),) + win]); v = L3['valid'][win]; w = ndi.gaussian_filter(v.astype(np.float32), 2.0)
qs = np.stack([ndi.gaussian_filter(np.where(v, q[i], 0), 2.0) / np.maximum(w, 1e-4) for i in range(3)]); dy = np.gradient(qs, axis=1); dx = np.gradient(qs, axis=2); N = np.cross(dx, dy, axis=0); N /= np.maximum(np.linalg.norm(N, axis=0), 1e-9)
nd = np.abs(np.tensordot(n, N, axes=(0, 0))); a3, b3, c3 = [np.asarray(abc[i][win]) for i in range(3)]
m = v & (L3['src'][win] == 1) & (nd > 0.65) & (b3 < 250) & (c3 > CLO - 80) & (c3 < CHI + 79) & (a3 > -999) & (a3 < 249)
AM0, AM1 = -1000, 250; ci = np.round(c3[m] - fc0).astype(int); ai = np.round(a3[m] - AM0).astype(int); sb = np.zeros((Hf, AM1 - AM0), np.float64); cnt = np.zeros(sb.shape); sm = np.zeros(sb.shape)
sb[:] = np.inf; np.minimum.at(sb, (ci, ai), b3[m]); np.add.at(cnt, (ci, ai), 1); mW = cnt > 0
# lower envelope along a (grey opening, 61 px): cells more than 5 voxels above it are other structures binned on the same (c, a) (arm of the lower chart under the blister, arcs) and are dropped
fvol = np.load(PO + 'fable0358_avantbeta/keep/FV.npy', mmap_mode='r'); FA0, FB0, FC0 = -1000, -250, -450; SWA0, SWA1, SWB0, SWB1 = -1000, -250, -250, 120
# layer orientation computed once for the whole range of sections (3-D arrays, tensor smoothed at sigma 5 in the plane and 3 along c)
_c0 = CLO - 6; _vol = np.asarray(fvol[_c0 - FC0:CHI + 6 - FC0, SWB0 - FB0:SWB1 - FB0, SWA0 - FA0:SWA1 - FA0]).astype(np.float32); _g = ndi.gaussian_filter(_vol, (1.0, 1.5, 1.5)); del _vol
_gb = np.gradient(_g, axis=1); _ga = np.gradient(_g, axis=2); del _g; _Jaa = ndi.gaussian_filter(_ga * _ga, (3, 5, 5)); _Jbb = ndi.gaussian_filter(_gb * _gb, (3, 5, 5)); _Jab = ndi.gaussian_filter(_ga * _gb, (3, 5, 5)); del _ga, _gb
_th = (0.5 * np.arctan2(2 * _Jab, _Jaa - _Jbb) + np.pi / 2).astype(np.float32); del _Jaa, _Jbb, _Jab; _CA = np.cos(_th); _SA = np.sin(_th); del _th; print('orientation field', _CA.shape, flush=True)
def orient(cc): return _CA[cc - _c0], _SA[cc - _c0]
def stream(cc, p, d0, a_stop, nmax=700):
    ca_, sa_ = orient(cc); pts = [np.array(p, float)]; d = np.array(d0, float); p = np.array(p, float)
    for _ in range(nmax):
        ia = p[0] - SWA0; ib = p[1] - SWB0
        if not (2 <= ia < SWA1 - SWA0 - 3 and 2 <= ib < SWB1 - SWB0 - 3): return None
        i0_, j0_ = int(ib), int(ia); fb_, fa_ = ib - i0_, ia - j0_; w_ = np.array([(1 - fb_) * (1 - fa_), (1 - fb_) * fa_, fb_ * (1 - fa_), fb_ * fa_])
        cq = ca_[i0_:i0_ + 2, j0_:j0_ + 2].ravel(); sq = sa_[i0_:i0_ + 2, j0_:j0_ + 2].ravel(); sgq = np.where(cq * cq[0] + sq * sq[0] < 0, -1.0, 1.0); t = np.array([(w_ * cq * sgq).sum(), (w_ * sq * sgq).sum()]); t /= max(np.linalg.norm(t), 1e-6)
        if t @ d < 0: t = -t
        d = 0.7 * d + 0.3 * t; d /= np.linalg.norm(d); p = p + d; pts.append(p.copy())
        if p[0] >= a_stop: return np.array(pts)
    return None
BIG = 1e6; er = ndi.minimum_filter1d(np.where(mW, sb, BIG), 61, axis=1); op = ndi.maximum_filter1d(np.where(er < BIG, er, -BIG), 61, axis=1); drop = mW & (sb > op + 5); print('floor cells dropped above the envelope', int(drop.sum())); mW &= ~drop
lowp = m.copy(); lowp[m] = (b3[m] <= sb[ci, ai] + 0.75) & mW[ci, ai]; cl = np.round(c3[lowp] - fc0).astype(int); al = np.round(a3[lowp] - AM0).astype(int); np.add.at(sm, (cl, al), L3['support'][win][lowp])
hW = np.where(mW, sb, 0).astype(np.float32); sW = (sm > 0) & mW
hWs, wW = nconv(hW, mW, 2.0); hWs = np.where(wW > 0.2, hWs, np.nan); print('floor cells', int(mW.sum()), 'measured', int(sW.sum()), flush=True)
# ---------------- foot of the flank and junction with the floor, section by section
xA = np.arange(AM0, AM1); cs = np.arange(CLO, CHI); bF = np.full(len(cs), np.nan); aJ = np.full(len(cs), np.nan); gap = np.full(len(cs), np.nan)
for k, c in enumerate(cs):
    row = c - fc0; cols = np.nonzero(big[row] & (bb < 450))[0]
    if len(cols) < 30: continue
    b = bb[cols]; runs = np.split(b, np.nonzero(np.diff(b) > 8)[0] + 1); runs = [r for r in runs if len(r) >= 20]
    if not runs: continue
    # foot = lowest point of the run that is above the floor (a tail of the flank state can dive under the floor level on another face: c < -340)
    r = runs[0]; fa = hs[row, (r - b0).astype(int)]; hw = hWs[row]; okw = np.isfinite(hw); fb = np.interp(fa, xA[okw], hw[okw], right=np.nan) if okw.sum() > 20 else np.full(len(r), np.nan)
    above = ~(r - fb < 2.0); run10 = ndi.minimum_filter1d(above.astype(np.uint8), 10, origin=-5, mode='nearest') > 0; j = np.nonzero(run10)[0]; bF[k] = r[j[0]] if len(j) else r[0]
bFs = medfill(bF); aFs = np.array([hs[c - fc0, int(round(b - b0))] for c, b in zip(cs, np.clip(bFs + 4, b0, BMAX - 1))])
for k, c in enumerate(cs):
    hw = hWs[c - fc0]; aa = np.nonzero(np.isfinite(hw))[0] + AM0
    if not len(aa) or not np.isfinite(aFs[k]): continue
    bw = hw[aa - AM0]; ss = sW[c - fc0][aa - AM0]; d = np.hypot(aa - aFs[k], bw - (bFs[k] + 4)); j = d.argmin()
    if d[j] < 14: aJ[k] = aa[j]; gap[k] = d[j]
    else:
        js = np.nonzero(aa > aFs[k] - 3)[0]
        if len(js): aJ[k] = aa[js[0]]; gap[k] = d[js[0]]
aJs = medfill(aJ); gaps = medfill(gap)
print('c, foot b / a, junction a, gap :'); print([(c, int(bFs[c - CLO]), int(aFs[c - CLO]), int(aJs[c - CLO]), int(gaps[c - CLO])) for c in range(CLO, CHI, 50)])
print('raw foot jitter |bF - smooth| median %.2f p90 %.2f ; sections without a raw foot %d, without a raw junction %d' % (np.nanmedian(np.abs(bF - bFs)), np.nanpercentile(np.abs(bF - bFs), 90), np.isnan(bF).sum(), np.isnan(aJ).sum()))
# ---------------- sections
mism = np.full(len(cs), np.nan); slen = np.full(len(cs), np.nan); gapL = np.full(len(cs), np.nan); ns = SFL + SRI + 1; PA = np.full((len(cs), ns), np.nan, np.float32); PB = np.full((len(cs), ns), np.nan, np.float32); LB = np.zeros((len(cs), ns), np.uint8); arcl = np.zeros(len(cs))
x = np.arange(AM0, AM1)
for k, c in enumerate(cs):
    row = c - fc0; bf = bFs[k] + 4; bs = np.arange(bf + SRI + 40, bf - 0.5, -1.0); jb = np.clip(np.round(bs - b0).astype(int), 0, Wf - 1); fl = np.stack([hs[row, jb], bs], 1)                     # flank, top -> foot
    lf = np.where(S[row, jb], np.where(cls[row, jb] == 1, 3, 4), 5).astype(np.uint8)
    hw = hWs[row]; okw = np.isfinite(hw); a_s = np.arange(aJs[k] + 4, aJs[k] + 4 + SFL + 40 + 0.5, 1.0); w5 = np.stack([a_s, np.interp(a_s, x[okw], hw[okw])], 1)                              # floor, junction -> right
    ia = np.clip(np.round(a_s - AM0).astype(int), 0, AM1 - AM0 - 1); lw = np.where(sW[row, ia], 1, 2).astype(np.uint8)
    p0 = fl[-1]; t0 = fl[-1] - fl[-16]; t0 /= np.linalg.norm(t0); p1 = w5[0]; t1 = w5[15] - w5[0]; t1 /= np.linalg.norm(t1); Lg = np.linalg.norm(p1 - p0)
    mid = None
    if Lg > 12:
        pts_ = stream(c, p0, t0, p1[0])
        if pts_ is not None and len(pts_) > 6:
            arc_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts_, axis=0), axis=1))]; mism[k] = p1[1] - pts_[-1, 1]; slen[k] = arc_[-1]; pts_[:, 1] += mism[k] * arc_ / arc_[-1]; mid = pts_[1:-1]; midlab = 6
    if mid is not None: pass
    elif Lg > 1.5:
        midlab = 0
        u = np.linspace(0, 1, max(int(Lg * 3), 8))[1:-1, None]; h00 = 2 * u ** 3 - 3 * u ** 2 + 1; h10 = u ** 3 - 2 * u ** 2 + u; h01 = -2 * u ** 3 + 3 * u ** 2; h11 = u ** 3 - u ** 2
        mid = h00 * p0 + h10 * (Lg * t0) + h01 * p1 + h11 * (Lg * t1)
    else: mid = np.zeros((0, 2)); midlab = 0
    line = np.concatenate([fl, mid, w5]); kind = np.concatenate([lf, np.full(len(mid), midlab, np.uint8), lw]); gapL[k] = Lg; arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    s0 = arc[len(fl) - 1]; arcl[k] = arc[len(fl) + len(mid)] - s0; sg = s0 - np.arange(-SFL, SRI + 1, dtype=np.float64)            # s = +SRI .. -SFL  <->  arc = s0 - s
    okr = (sg >= 0) & (sg <= arc[-1]); PA[k, okr] = np.interp(sg[okr], arc, line[:, 0]); PB[k, okr] = np.interp(sg[okr], arc, line[:, 1]); LB[k, okr] = kind[np.clip(np.searchsorted(arc, sg[okr]), 0, len(kind) - 1)]
V = np.isfinite(PA); print('sections x samples', PA.shape, 'finite %.4f' % V.mean(), '| bridge arc length px: median %.1f p90 %.1f max %.1f' % (np.median(arcl), np.percentile(arcl, 90), arcl.max()))
def sm(M, sig=2.0):
    w = ndi.gaussian_filter1d(V.astype(np.float32), sig, axis=0); return np.where(V, ndi.gaussian_filter1d(np.where(V, M, 0), sig, axis=0) / np.maximum(w, 1e-6), np.nan)
PA = sm(PA, 3.0); PB = sm(PB, 3.0)
ok_ = np.isfinite(mism); print('sections bridged by a streamline: %d of %d ; straight gap px pct 5/50/95 %s ; streamline length px pct 5/50/95 %s ; mismatch at the lower limb before the shear (voxels): median %.1f, |.| pct 50/75/90 %s ; within 5 voxels: %.0f %% ; within 10: %.0f %%' % (ok_.sum(), len(cs), np.nanpercentile(gapL, [5, 50, 95]).round(0), np.nanpercentile(slen, [5, 50, 95]).round(0), np.nanmedian(mism), np.nanpercentile(np.abs(mism), [50, 75, 90]).round(1), 100 * (np.abs(mism[ok_]) < 5).mean(), 100 * (np.abs(mism[ok_]) < 10).mean()))
# ---------------- grid quality: length of the c-step and of the s-step, shear between neighbouring sections
da_s = np.gradient(PA, axis=1); db_s = np.gradient(PB, axis=1); ls = np.hypot(da_s, db_s); da_c = np.gradient(PA, axis=0); db_c = np.gradient(PB, axis=0); lc = np.sqrt(1 + da_c ** 2 + db_c ** 2); sh = (da_c * da_s + db_c * db_s) / np.maximum(ls, 1e-6)
print('s-step length pct 1/50/99 %s ; c-step length pct 1/50/99 %s ; shear (tangential slip per section, px) pct 1/5/50/95/99 %s' % (np.nanpercentile(ls, [1, 50, 99]).round(3), np.nanpercentile(lc, [1, 50, 99]).round(3), np.nanpercentile(sh, [1, 5, 50, 95, 99]).round(3)))
d2 = np.abs(sh - ndi.gaussian_filter1d(np.nan_to_num(sh), 8.0, axis=0)); print('slip jitter (|slip - smooth over 8 sections|) median %.3f p90 %.3f p99 %.3f px' % (np.nanmedian(d2), np.nanpercentile(d2, 90), np.nanpercentile(d2, 99)))
np.savez_compressed(K + 'patch4.npz', mism=mism, slen=slen, gapL=gapL, PA=PA, PB=PB, LB=LB, box=np.array([CLO, CHI, SFL, SRI]), bF=bFs, aF=aFs, aJ=aJs, gap=gaps, bF_raw=bF, aJ_raw=aJ, arcl=arcl, state=STATE)
print('labels', {int(k): int(v) for k, v in zip(*np.unique(LB[V], return_counts=True))}); print('PATCH_DONE')
