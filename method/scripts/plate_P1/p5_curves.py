"""p5_curves.py : section curves of the sheet through the fold, c = CLO..CHI.
floor  = lower limb, from the union surface X3 (chart of W5 only), height field b(a) tracked from the right;
rising = upper limb, from the flank state RB2 of fable0358_flanc (a(b), measured air faces and joints);
junction at the foot of the rising limb. Output: keep/curves.npz = P(c, s) in fold coordinates on a unit arclength grid (s = 0 at the foot),
source label per node (1 floor measured, 2 floor not measured, 3 rising air, 4 rising joint, 0 interpolated)."""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
D = '/dev/shm/pommeret_fable0358_plaque/'; PO = '/workdir/pommeret/ink0306/prix_out/'; K = '/dev/shm/pommeret_fable0358_plaque/keep/'
CLO, CHI, AMAX, SFL, SRI = -460, 520, 230, 860, 760
f = np.load(PO + 'fable0358_avantbeta/keep/FV_frame.npz'); o, tr, tc, n = f['o'], f['tr'], f['tc'], f['n']
g = np.load(PO + 'fable0358_flanc2/keep/X3_geom.npz'); Q = g['Q']; valid = g['valid']; sup = g['support']; src = g['src']
ys, xs = np.nonzero(valid & (src == 1)); q = Q[:, ys, xs].T - o; a = q @ tr; b = q @ n; c = q @ tc; sp = sup[ys, xs]
m = (c > CLO - 1) & (c < CHI + 1) & (a < AMAX + 2) & (a > -1100); a, b, c, sp = a[m], b[m], c[m], sp[m]; print('W5 points', m.sum())
s = np.load(PO + 'fable0358_flanc/keep/RB2.npz'); rc0, rc1, rb0, rb1 = s['grid']; RA = s['A']; RS = s['S']; Rcls = s['cls']
nc = CHI - CLO; NA = AMAX + 1101
# floor height map b(c, a): lowest W5 point per cell
ci = np.round(c - CLO).astype(int); ai = np.round(a + 1100).astype(int); ok = (ci >= 0) & (ci < nc) & (ai >= 0) & (ai < NA)
FB = np.full((nc, NA), np.inf, np.float32); np.minimum.at(FB, (ci[ok], ai[ok]), b[ok].astype(np.float32)); FS = np.zeros((nc, NA), bool)
low = ok & (b <= FB[np.clip(ci, 0, nc - 1), np.clip(ai, 0, NA - 1)] + 0.75); FS[ci[low & sp], ai[low & sp]] = True; FB[~np.isfinite(FB)] = np.nan
# foot of the rising limb per section: lowest measured b of RB2 (run of >= 6 px), then smoothed along c
foot_b = np.full(nc, np.nan); foot_a = np.full(nc, np.nan)
for i in range(nc):
    row = RA[CLO + i - rc0]; fin = np.isfinite(row) & RS[CLO + i - rc0]; lab, nl = ndi.label(fin)
    if nl == 0: continue
    sz = ndi.sum(fin, lab, np.arange(1, nl + 1)); good = np.isin(lab, np.nonzero(sz >= 6)[0] + 1); idx = np.nonzero(good)[0]
    if len(idx) == 0: continue
    foot_b[i] = idx[0] + rb0; foot_a[i] = row[idx[0]]
def smooth1(v, k=31):
    w = np.isfinite(v); x = np.arange(len(v)); v = np.interp(x, x[w], v[w]); v = ndi.median_filter(v, k, mode='nearest'); return ndi.gaussian_filter1d(v, 6, mode='nearest')
fb_s = smooth1(foot_b); fa_s = smooth1(foot_a)
print('foot a/b at c=-300,-200,-100,0,100,200,300,400:', [(int(fa_s[cc - CLO]), int(fb_s[cc - CLO])) for cc in (-300, -200, -100, 0, 100, 200, 300, 400)])
print('raw foot jitter: |b-smooth| median %.1f p90 %.1f' % (np.nanmedian(np.abs(foot_b - fb_s)), np.nanpercentile(np.abs(foot_b - fb_s), 90)))
P = np.full((nc, SFL + SRI + 1, 2), np.nan, np.float32); L = np.zeros((nc, SFL + SRI + 1), np.uint8); stats = []
for i in range(nc):
    # rising limb: RB2 samples from the (raw) foot upwards
    row = RA[CLO + i - rc0]; rs = RS[CLO + i - rc0]; rk = Rcls[CLO + i - rc0]; bb = np.arange(rb0, rb1)
    j0 = int(np.nan_to_num(foot_b[i], nan=fb_s[i])) - rb0; sel = np.isfinite(row) & rs; sel[:max(j0, 0)] = False
    rb_ = bb[sel].astype(np.float64); ra_ = row[sel].astype(np.float64); rl_ = np.where(rk[sel] == 1, 3, 4)
    # reject isolated outliers of the rising limb (jump > 12 voxels to both neighbours)
    if len(rb_) > 5:
        d = np.abs(ra_ - ndi.median_filter(ra_, 9, mode='nearest')); keep = d < 12; rb_, ra_, rl_ = rb_[keep], ra_[keep], rl_[keep]
    # floor: track b(a) from the right end to the foot
    fa0 = ra_[0] if len(ra_) else fa_s[i]; fb0 = rb_[0] if len(rb_) else fb_s[i]
    aa = np.arange(AMAX, int(np.floor(fa0)) + 2, -1); fbrow = FB[i, aa + 1100]; fsrow = FS[i, aa + 1100]
    prev = np.nan; fl_a = []; fl_b = []; fl_l = []
    for k_, av in enumerate(aa):
        v = fbrow[k_]
        if not np.isfinite(v): continue
        if np.isfinite(prev) and abs(v - prev) > 6 + 0.6 * abs(av - pa): continue
        fl_a.append(av); fl_b.append(v); fl_l.append(1 if fsrow[k_] else 2); prev = v; pa = av
    fl_a = np.array(fl_a, float); fl_b = np.array(fl_b, float); fl_l = np.array(fl_l)
    # drop floor points that are above the foot by more than the wedge allows (arm of the lower chart climbing the rising limb)
    if len(fl_a):
        keep = ~((fl_a < fa0 + 40) & (fl_b > fb0 + 12 + 0.25 * (fl_a - fa0))); fl_a, fl_b, fl_l = fl_a[keep], fl_b[keep], fl_l[keep]
    ca = np.concatenate([fl_a, ra_]); cb = np.concatenate([fl_b, rb_]); cl = np.concatenate([fl_l, rl_]); nf = len(fl_a)
    if nf < 20 or len(ra_) < 20: stats.append((i + CLO, nf, len(ra_), np.nan)); continue
    seg = np.hypot(np.diff(ca), np.diff(cb)); t = np.concatenate([[0], np.cumsum(seg)]); gapj = seg[nf - 1]; t0 = t[nf] ; t -= t0  # s = 0 at the foot
    sg = np.arange(-SFL, SRI + 1); inr = (sg >= t[0]) & (sg <= t[-1])
    P[i, inr, 0] = np.interp(sg[inr], t, ca); P[i, inr, 1] = np.interp(sg[inr], t, cb)
    kk = np.clip(np.searchsorted(t, sg[inr]), 1, len(t) - 1); near = np.where(np.abs(t[kk] - sg[inr]) < np.abs(t[kk - 1] - sg[inr]), kk, kk - 1); dist = np.minimum(np.abs(t[kk] - sg[inr]), np.abs(t[kk - 1] - sg[inr]))
    lab_ = cl[near].copy(); lab_[(t[kk] - t[kk - 1] > 2.5) & (dist > 0.75)] = 0; L[i, inr] = lab_
    stats.append((i + CLO, nf, len(ra_), gapj))
st = np.array(stats); print('junction gap floor->foot: median %.1f p90 %.1f max %.1f ; sections without curve %d' % (np.nanmedian(st[:, 3]), np.nanpercentile(st[:, 3], 90), np.nanmax(st[:, 3]), np.isnan(st[:, 3]).sum()))
np.savez_compressed(K + 'curves.npz', P=P, L=L, box=np.array([CLO, CHI, SFL, SRI]), foot_a=foot_a, foot_b=foot_b, stats=st)
print('labels', {int(k): int(v) for k, v in zip(*np.unique(L, return_counts=True))}, 'finite', np.isfinite(P[..., 0]).mean())
