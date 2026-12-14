"""patches.py FLANK_STATE.npz OUT.npz [margin=24] : the three patches of the joined surface, each as a dense 3-D position field (zyx) on its own grid,
all seen from the air side without mirroring (rows = down the columns of writing, columns = to the right):
  W5     : chart of fable0358_contact (rows/cols = its own pixels), cut to the left of the hinge junction (where its surface leaves the sheet);
  flank  : limb state a = A(c, b) -> grid (c, -b), smooth positions, holes filled, margin around the measured support;
  bridge : hinge strip, section by section (c = const): 90 px of the measured flank above its foot, a cubic Hermite arc from the foot of the flank
           to the junction with W5 (a few voxels where both meet, up to ~130 voxels at row 4), then 90 px of W5 ; unit arc-length sampling.
CT only, no ink information. The Hermite arc is a GUIDE: the interface is re-measured later on the flattened surface (snap)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
PO = '/workdir/pommeret/ink0306/prix_out/'
st = np.load(sys.argv[1]); out = sys.argv[2]; margin = int(sys.argv[3]) if len(sys.argv) > 3 else 24
f = np.load(PO + 'fable0358_avantbeta/keep/FV_frame.npz'); o, tr, tc, n = [f[k].astype(np.float64) for k in ('o', 'tr', 'tc', 'n')]
g5 = np.load(PO + 'fable0358_contact/keep/W5_geom.npz'); Q5 = g5['Q'].astype(np.float32); V5 = g5['valid']; S5 = g5['support']
def nconv(h, m, sig):
    a_ = ndi.gaussian_filter(np.where(m, h, 0).astype(np.float32), sig); b_ = ndi.gaussian_filter(m.astype(np.float32), sig); return a_ / np.maximum(b_, 1e-6), b_
def smoothfill(A, S):
    hm = np.where(S, ndi.median_filter(np.where(S, A, 0), 3), np.nan); hm = np.where(S & (np.abs(hm - A) < 2), hm, A)
    h4, w4 = nconv(hm, S, 4.0); h16, w16 = nconv(hm, S, 16.0); h48, w48 = nconv(hm, S, 48.0)
    hs = np.where(w4 > 0.3, h4, np.where(w16 > 0.05, h16, h48)); hs2 = ndi.gaussian_filter(hs, 3.0); return np.where(w4 > 0.6, hs, hs2).astype(np.float32)
# ---------------- flank
A = st['A']; S = st['S']; cls = st['cls']; c0, c1, b0, b1 = map(int, st['grid'])
ys, xs = np.nonzero(S); y0, y1, x0, x1 = max(ys.min() - margin, 0), min(ys.max() + margin + 1, A.shape[0]), max(xs.min() - margin, 0), min(xs.max() + margin + 1, A.shape[1])
A = A[y0:y1, x0:x1]; S = S[y0:y1, x0:x1]; cls = cls[y0:y1, x0:x1]; c0 += y0; b0 += x0
hs = smoothfill(A, S); Vf = ndi.distance_transform_edt(~S) <= margin
# drop small islands of the support (not connected to the main face within the margin)
lab, nl = ndi.label(Vf); sz = ndi.sum(Vf, lab, range(1, nl + 1)); Vf &= np.isin(lab, 1 + np.nonzero(sz > 0.02 * sz.max())[0])
Hf, Wf = hs.shape; cc = (np.arange(Hf) + c0).astype(np.float32)[:, None]; bb = (np.arange(Wf) + b0).astype(np.float32)[None, :]
Qf = (o[:, None, None] + cc[None] * tc[:, None, None] + hs[None] * tr[:, None, None] + bb[None] * n[:, None, None]).astype(np.float32)
Qf = Qf[:, :, ::-1].copy(); Vff = Vf[:, ::-1].copy(); Sff = S[:, ::-1].copy(); clsf = cls[:, ::-1].copy()      # columns = -b
print('flank grid', Qf.shape, 'valid mm2', Vff.sum() * 9.362e-3 ** 2, 'support mm2', Sff.sum() * 9.362e-3 ** 2, 'c0 b0', c0, b0)
# ---------------- W5 in the fold frame, as a height field b = hW(c, a) near the hinge
ys, xs = np.nonzero(V5); P = Q5[:, ys, xs].T.astype(np.float64) - o; wa = P @ tr; wb = P @ n; wc = P @ tc; ws = S5[ys, xs]; wn = g5['N'][:, ys, xs].T.astype(np.float64) @ n
CM0, CM1, AM0, AM1 = -500, 1400, -1150, 320
m = (wc >= CM0) & (wc < CM1 - 1) & (wa >= AM0) & (wa < AM1 - 1) & (wb < 400) & (wn > 0.7)          # flat limb only (W5 also climbs the flank at row 2)
ci = np.round(wc[m] - CM0).astype(int); ai = np.round(wa[m] - AM0).astype(int)
hW = np.full((CM1 - CM0, AM1 - AM0), np.nan, np.float32); sW = np.zeros(hW.shape, bool); hW[ci, ai] = wb[m]; sW[ci, ai] = ws[m]
mW = np.isfinite(hW); hWs, wW = nconv(np.nan_to_num(hW), mW, 2.0); hWs = np.where(wW > 0.2, hWs, np.nan)
# ---------------- foot of the flank and junction with W5, section by section
Sc = ndi.binary_closing(S, iterations=4); lab, nl = ndi.label(Sc); sz = ndi.sum(Sc, lab, range(1, nl + 1)); big = np.isin(lab, 1 + np.nonzero(sz > 20000)[0]) & S
CB0, CB1 = -330, 860; OV = 90; cs = np.arange(CB0, CB1); bF = np.full(len(cs), np.nan); aJ = np.full(len(cs), np.nan); gap = np.full(len(cs), np.nan)
for k, c in enumerate(cs):
    row = c - c0
    if not (0 <= row < Hf): continue
    cols = np.nonzero(big[row] & (bb[0] < 450))[0]
    if len(cols) < 30: continue
    b = bb[0, cols]; runs = np.split(b, np.nonzero(np.diff(b) > 8)[0] + 1); runs = [r for r in runs if len(r) >= 20]
    if not runs: continue
    bF[k] = runs[0][0]
def medfill(v, w=21):
    x = np.arange(len(v)); okv = np.isfinite(v); v2 = np.interp(x, x[okv], v[okv]); return ndi.gaussian_filter1d(ndi.median_filter(v2, w, mode='nearest'), 3.0, mode='nearest')
bFs = medfill(bF)
aFs = np.array([hs[c - c0, int(round(b - b0))] if 0 <= c - c0 < Hf else np.nan for c, b in zip(cs, np.clip(bFs + 4, b0, b0 + Wf - 1))])
for k, c in enumerate(cs):
    hw = hWs[c - CM0]; aa = np.nonzero(np.isfinite(hw))[0] + AM0
    if not len(aa) or not np.isfinite(aFs[k]): continue
    bw = hw[aa - AM0]; ss = sW[c - CM0][aa - AM0]; d = np.hypot(aa - aFs[k], bw - (bFs[k] + 4)); j = d.argmin()
    if d[j] < 14: aJ[k] = aa[j]; gap[k] = d[j]
    else:
        js = np.nonzero((aa > aFs[k] - 3) & ss)[0]
        if len(js): aJ[k] = aa[js[0]]; gap[k] = d[js[0]]
aJs = medfill(aJ); gaps = medfill(gap)
print('junction a_J at c = -300, 0, 300, 600, 800 :', [round(float(aJs[c - CB0])) for c in (-300, 0, 300, 600, 800)], ' gap px :', [round(float(gaps[c - CB0])) for c in (-300, 0, 300, 600, 800)])
# ---------------- bridge rows
rows = []; kinds = []
for k, c in enumerate(cs):
    row = c - c0; bf = bFs[k] + 4
    bs = np.arange(bf + OV, bf - 0.5, -1.0); jb = np.clip(np.round(bs - b0).astype(int), 0, Wf - 1); fl = np.stack([hs[row, jb], bs], 1)             # flank, top -> foot
    a_s = np.arange(aJs[k] + 4, aJs[k] + 4 + OV + 0.5, 1.0); hw = hWs[c - CM0]; x = np.arange(AM0, AM1); okw = np.isfinite(hw)
    if okw.sum() < 20: rows.append(None); kinds.append(None); continue
    w5 = np.stack([a_s, np.interp(a_s, x[okw], hw[okw])], 1)                                                                                              # W5, junction -> right
    p0 = fl[-1]; t0 = fl[-1] - fl[-16]; t0 /= np.linalg.norm(t0); p1 = w5[0]; t1 = w5[15] - w5[0]; t1 /= np.linalg.norm(t1); L = np.linalg.norm(p1 - p0)
    if L > 1.5:
        u = np.linspace(0, 1, max(int(L * 3), 8))[1:-1, None]; h00 = 2 * u ** 3 - 3 * u ** 2 + 1; h10 = u ** 3 - 2 * u ** 2 + u; h01 = -2 * u ** 3 + 3 * u ** 2; h11 = u ** 3 - u ** 2
        mid = h00 * p0 + h10 * (L * t0) + h01 * p1 + h11 * (L * t1)
    else: mid = np.zeros((0, 2))
    line = np.concatenate([fl, mid, w5]); kind = np.concatenate([np.ones(len(fl), np.uint8), np.full(len(mid), 2, np.uint8), np.full(len(w5), 3, np.uint8)])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]; s = np.arange(0, arc[-1], 1.0)
    rows.append(np.stack([np.interp(s, arc, line[:, 0]), np.interp(s, arc, line[:, 1])], 1)); kinds.append(kind[np.clip(np.searchsorted(arc, s), 0, len(kind) - 1)])
Wb = max(len(r) for r in rows if r is not None); Ab = np.full((len(cs), Wb), np.nan, np.float32); Bb = np.full((len(cs), Wb), np.nan, np.float32); Kb = np.zeros((len(cs), Wb), np.uint8)
for k, r in enumerate(rows):
    if r is None: continue
    Ab[k, :len(r)] = r[:, 0]; Bb[k, :len(r)] = r[:, 1]; Kb[k, :len(r)] = kinds[k]
Vb = np.isfinite(Ab);
# light smoothing along c (the sections are independent)
def sm(M):
    w = ndi.gaussian_filter1d(Vb.astype(np.float32), 2.0, axis=0); return np.where(Vb, ndi.gaussian_filter1d(np.where(Vb, M, 0), 2.0, axis=0) / np.maximum(w, 1e-6), np.nan)
Ab = sm(Ab); Bb = sm(Bb)
Qb = (o[:, None, None] + cs[None, :, None].astype(np.float64) * tc[:, None, None] + np.nan_to_num(Ab)[None] * tr[:, None, None] + np.nan_to_num(Bb)[None] * n[:, None, None]).astype(np.float32)
print('bridge grid', Qb.shape, 'valid px', int(Vb.sum()), 'gap (Hermite) px', int((Kb == 2).sum()), 'mm2 %.2f' % ((Kb == 2).sum() * 9.362e-3 ** 2))
# ---------------- cut of W5 to the left of the junction (its surface there is the lamella below, or an extrapolation)
c5 = np.full(V5.shape, np.nan, np.float32); a5 = np.full(V5.shape, np.nan, np.float32); c5[ys, xs] = wc; a5[ys, xs] = wa
k5 = np.clip(np.round(np.nan_to_num(c5) - CB0).astype(int), 0, len(cs) - 1); inr = (c5 >= CB0 + 60) & (c5 < CB1)
cut = V5 & inr & (a5 < aJs[k5] + 2)
# near the fold, the unmeasured extension of W5 (prolonged by slope guidance in fable0358_contact) is not certified: keep only the measured face there
S5c = ndi.binary_closing(S5, iterations=12) & V5
zone = ((c5 >= CB0) & (c5 < CB1) & (a5 < aJs[k5] + 250)) | ((c5 >= -520) & (c5 < CB0) & (a5 < -150))
cut |= V5 & zone & ~S5c
# below the bridge range: keep W5 as it is ; above (row 2): W5 itself climbs the flank
V5c = V5 & ~cut; print('W5 valid px', int(V5.sum()), 'cut', int(cut.sum()), '(%.1f mm2)' % (cut.sum() * 9.362e-3 ** 2))
np.savez_compressed(out, Q5=Q5, V5=V5c, S5=S5 & V5c, cut5=cut, Qf=Qf, Vf=Vff, Sf=Sff, clsf=clsf, f_c0=c0, f_bmax=b0 + Wf - 1, Qb=Qb, Vb=Vb, Kb=Kb, b_c0=CB0,
                    aJ=aJs, bF=bFs, gap=gaps, cs=cs, aJ_raw=aJ, bF_raw=bF, gap_raw=gap)
print('PATCHES_DONE', out)
