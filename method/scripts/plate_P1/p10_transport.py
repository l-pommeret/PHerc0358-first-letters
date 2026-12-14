"""p10_transport.py TAG : consensus / controls of earlier surfaces (W5, WL, X1) resampled on the chart of TAG at the same 3D points (nearest neighbour <= 3 voxels),
and distance from TAG to each earlier surface (any valid point)."""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy.spatial import cKDTree
T = sys.argv[1]; D = '/dev/shm/pommeret_fable0358_plaque/'; PO = '/workdir/pommeret/ink0306/prix_out/'
g = np.load(D + '%s_geom.npz' % T); Q = g['Q']; val = g['valid']; H, W = val.shape; ty, tx = np.nonzero(val); pts = Q[:, ty, tx].T; lo = pts.min(0) - 8; hi = pts.max(0) + 8
out = {}
for nm, gf, mp in [('W5', 'fable0358_contact/keep/W5_geom.npz', 'fable0358_contact/maps/W5_%s.npz'), ('WL', 'fable0358_avantbeta/keep/WL_geom.npz', 'fable0358_avantbeta/maps/WL_%s.npz'), ('X1', 'fable0358_flanc/keep/X1_geom.npz', 'fable0358_flanc/maps/X1_%s.npz')]:
    s = np.load(PO + gf); SQ = s['Q']; SV = s['valid']; SQ = np.asarray(SQ, np.float32); inb = SV & np.isfinite(SQ).all(0)
    for i_ in range(3): inb &= (SQ[i_] >= lo[i_]) & (SQ[i_] <= hi[i_])
    inb[1::2] = False; inb[:, 1::2] = False; ys, xs = np.nonzero(inb); print(nm, 'source points', len(ys), flush=True); tree = cKDTree(SQ[:, ys, xs].T.astype(np.float64), balanced_tree=False)
    d, k = tree.query(pts.astype(np.float64), workers=6, distance_upper_bound=40.0); k = np.minimum(k, len(ys) - 1); d = np.where(np.isfinite(d), d, 40.0); dm = np.full((H, W), np.nan, np.float32); dm[ty, tx] = d; out[nm + '_dist'] = dm; ok = d <= 3.0
    sm = np.full((H, W), np.nan, np.float32); sm[ty[ok], tx[ok]] = s['support'][ys[k[ok]], xs[k[ok]]]; out[nm + '_support'] = sm
    for t in ['cons_rv3tta', 'rv3_o+00_forward', 'rv3_o+00_reverse_shuffle']:
        m = np.load(PO + mp % t)['array'].astype(np.float32); o_ = np.full((H, W), np.nan, np.float32); o_[ty[ok], tx[ok]] = m[ys[k[ok]], xs[k[ok]]]; out[nm + '_' + t] = o_
    print(nm, 'within 3 vox: %.1f %% of chart ; distance quantiles' % (100 * ok.mean()), np.percentile(d, [50, 75, 90, 95, 99]).round(1))
np.savez_compressed(D + '%s_transport.npz' % T, **out)
