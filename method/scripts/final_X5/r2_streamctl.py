"""r2_streamctl.py : control of the layer-streamline test at row 4.  The streamline of s1b_patch4.py starts on the face at the foot of the flank and is compared
with the beginning of the lower limb (W5 of X3).  Here the same streamline is started 0, 6, 12, 18 and 24 voxels INSIDE the pack (behind the face, i.e. one or two
lamellae deeper): if the method resolves the layers, the end of the streamline must then fall that much below the lower limb.  CT only."""
import sys, json, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
PO = '/workdir/pommeret/ink0306/prix_out/'; K = '/dev/shm/pommeret_fable0358_x5/keep/'
p = np.load(K + 'patch4.npz'); CLO, CHI, SFL, SRI = map(int, p['box']); bF, aF, aJ = p['bF'], p['aF'], p['aJ']; PA, PB, LB = p['PA'], p['PB'], p['LB']
fvol = np.load(PO + 'fable0358_avantbeta/keep/FV.npy', mmap_mode='r'); FA0, FB0, FC0 = -1000, -250, -450; SWA0, SWA1, SWB0, SWB1 = -1000, -250, -250, 120
_c0 = CLO - 6; _vol = np.asarray(fvol[_c0 - FC0:CHI + 6 - FC0, SWB0 - FB0:SWB1 - FB0, SWA0 - FA0:SWA1 - FA0]).astype(np.float32); _g = ndi.gaussian_filter(_vol, (1.0, 1.5, 1.5)); del _vol
_gb = np.gradient(_g, axis=1); _ga = np.gradient(_g, axis=2); del _g; _Jaa = ndi.gaussian_filter(_ga * _ga, (3, 5, 5)); _Jbb = ndi.gaussian_filter(_gb * _gb, (3, 5, 5)); _Jab = ndi.gaussian_filter(_ga * _gb, (3, 5, 5)); del _ga, _gb
_th = (0.5 * np.arctan2(2 * _Jab, _Jaa - _Jbb) + np.pi / 2).astype(np.float32); del _Jaa, _Jbb, _Jab; _CA = np.cos(_th); _SA = np.sin(_th); del _th
def stream(cc, p_, d0, a_stop, nmax=700):
    ca_, sa_ = _CA[cc - _c0], _SA[cc - _c0]; d = np.array(d0, float); q = np.array(p_, float)
    for _ in range(nmax):
        ia = q[0] - SWA0; ib = q[1] - SWB0
        if not (2 <= ia < SWA1 - SWA0 - 3 and 2 <= ib < SWB1 - SWB0 - 3): return None
        i0_, j0_ = int(ib), int(ia); fb_, fa_ = ib - i0_, ia - j0_; w_ = np.array([(1 - fb_) * (1 - fa_), (1 - fb_) * fa_, fb_ * (1 - fa_), fb_ * fa_])
        cq = ca_[i0_:i0_ + 2, j0_:j0_ + 2].ravel(); sq = sa_[i0_:i0_ + 2, j0_:j0_ + 2].ravel(); sg = np.where(cq * cq[0] + sq * sq[0] < 0, -1.0, 1.0); t = np.array([(w_ * cq * sg).sum(), (w_ * sq * sg).sum()]); t /= max(np.linalg.norm(t), 1e-6)
        if t @ d < 0: t = -t
        d = 0.7 * d + 0.3 * t; d /= np.linalg.norm(d); q = q + d
        if q[0] >= a_stop: return q
    return None
offs = [0, 6, 12, 18, 24]; res = {o: [] for o in offs}; gaps = []
for c in range(CLO + 20, CHI - 4, 4):
    k = c - CLO; lab = LB[k]; i6 = np.nonzero(lab == 6)[0]
    if len(i6) < 30: continue
    p0 = np.array([PA[k, SFL], PB[k, SFL]], float); up = np.array([PA[k, SFL + 15], PB[k, SFL + 15]], float); d0 = p0 - up; d0 /= np.linalg.norm(d0); nrm = np.array([d0[1], -d0[0]]); nrm = nrm if nrm[0] < 0 else -nrm
    j1 = i6.min() - 1; p1 = np.array([PA[k, j1], PB[k, j1]], float); gaps.append(np.linalg.norm(p1 - p0))
    for o in offs:
        q = stream(c, p0 + o * nrm, d0, p1[0]); res[o].append(np.nan if q is None else p1[1] - q[1])
out = dict(sections=len(gaps), straight_gap_px_median=float(np.median(gaps)), by_start_offset_inside_voxels={})
for o in offs:
    m = np.array(res[o]); ok = np.isfinite(m); out['by_start_offset_inside_voxels'][o] = dict(reached=int(ok.sum()), mismatch_median=round(float(np.median(m[ok])), 1), mismatch_quartiles=[round(float(v), 1) for v in np.percentile(m[ok], [25, 75])], within_5_voxels=round(float((np.abs(m[ok]) < 5).mean()), 3), within_10_voxels=round(float((np.abs(m[ok]) < 10).mean()), 3))
    print('start %2d voxels inside: reached %d/%d ; lower limb minus end of streamline: median %+.1f, quartiles %s ; within 5 voxels %.0f %%, within 10 voxels %.0f %%' % (o, ok.sum(), len(m), np.median(m[ok]), np.percentile(m[ok], [25, 75]).round(1), 100 * (np.abs(m[ok]) < 5).mean(), 100 * (np.abs(m[ok]) < 10).mean()))
json.dump(out, open('/dev/shm/pommeret_fable0358_x5/private/row4_layer_streamline_control.json', 'w'), indent=1)
