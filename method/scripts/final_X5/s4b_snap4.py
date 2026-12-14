"""s4b_snap4.py (s4_snap.py for the second graft, row 4; the labels of both grafts are carried) IN_geom.npz SRC_geom.npz OUT_geom.npz : the grafted part of the re-flattened surface is re-centred on the air->papyrus interface nearest to it
(thick slab of +-24 voxels rendered along the normals, method and thresholds of snap_flat.py), the rest of the surface keeps the positions of X3.
The labels of the graft (model coordinates c, s; source label; plate) are carried to the new chart.  Writes also the window slab (for the air-gap map)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from snaplib import crossings, pick
import ct
g = np.load(sys.argv[1]); s = np.load(sys.argv[2]); out = sys.argv[3]; Q = g['Q'].astype(np.float32); valid = g['valid']; sx = np.nan_to_num(g['srcx']); sy = np.nan_to_num(g['srcy']); H, W = valid.shape
samp = lambda a_, o_=0: np.where(valid, ndi.map_coordinates(a_.astype(np.float32), [sy, sx], order=o_, mode='nearest'), 0)
graft1 = samp(s['graft']) > 0.5; carry = dict(graft=graft1, plate=samp(s['plate']) > 0.5, graft_label=samp(s['graft_label']).astype(np.uint8), graft_measured=samp(s['graft_measured']) > 0.5, graft_c=np.where(graft1, samp(np.nan_to_num(s['graft_c'], nan=-9999.)), np.nan).astype(np.float32), graft_s=np.where(graft1, samp(np.nan_to_num(s['graft_s'], nan=-9999.)), np.nan).astype(np.float32))
graft = samp(s['graft4']) > 0.5; gw = samp(s['graft4_weight'], 1); carry.update(graft4=graft, band4=samp(s['band4']) > 0.5, graft4_label=samp(s['graft4_label']).astype(np.uint8), graft4_c=np.where(graft, samp(np.nan_to_num(s['graft4_c'], nan=-9999.)), np.nan).astype(np.float32), graft4_s=np.where(graft, samp(np.nan_to_num(s['graft4_s'], nan=-9999.)), np.nan).astype(np.float32))
ys, xs = np.nonzero(graft); M = 96; y0, y1, x0, x1 = max(0, ys.min() - M), min(H, ys.max() + M), max(0, xs.min() - M), min(W, xs.max() + M); win = (slice(y0, y1), slice(x0, x1)); v = valid[win]; print('window y %d-%d x %d-%d ; graft %.2f mm2' % (y0, y1, x0, x1, graft.sum() * 9.362e-3 ** 2), flush=True)
q = Q[(slice(None),) + win]; w = ndi.gaussian_filter(v.astype(np.float32), 1.5); P = np.stack([ndi.gaussian_filter(np.where(v, q[i], 0), 1.5) / np.maximum(w, 1e-4) for i in range(3)])
w2 = ndi.gaussian_filter(v.astype(np.float32), 3.0); Pn = np.stack([ndi.gaussian_filter(np.where(v, q[i], 0), 3.0) / np.maximum(w2, 1e-4) for i in range(3)])
pr = np.gradient(Pn, axis=1); pc = np.gradient(Pn, axis=2); N = -np.cross(pc[::-1], pr[::-1], axisa=0, axisb=0, axisc=0)[::-1]; N /= np.maximum(np.linalg.norm(N, axis=0), 1e-8)          # air side, as in s7_mesh2chart.py
C = 24; D = 2 * C + 1; h, wd = v.shape; lo = np.floor(np.array([(P[i] - C * np.abs(N[i]))[v].min() for i in range(3)]) - 4).astype(int); hi = np.ceil(np.array([(P[i] + C * np.abs(N[i]))[v].max() for i in range(3)]) + 5).astype(int)
blk = ct.load(lo, hi); st = np.zeros((D, h, wd), np.uint8)
for i in range(D):
    pts = P - (i - C) * N - lo[:, None, None]; vals = ndi.map_coordinates(blk, pts, order=1, mode='constant', cval=0, prefilter=False); vals[~v] = 0; st[i] = np.clip(vals + .5, 0, 255).astype('u1')
del blk
G = np.empty(st.shape, np.float32)
for k in range(D): G[k] = ndi.gaussian_filter(st[k].astype(np.float32), 1.5)
Cr = crossings(G, 100.0, 92.0, 2)
def nconv(h_, m_, sig):
    a_ = ndi.gaussian_filter(np.where(m_, h_, 0).astype(np.float32), sig); b_ = ndi.gaussian_filter(m_.astype(np.float32), sig); return a_ / np.maximum(b_, 1e-6), b_
prior = np.full((h, wd), float(C), np.float32); hh = pick(Cr, G, prior, 100.0, maxd=5.0); f = np.isfinite(hh) & v; p16, w16 = nconv(hh, f, 16.0); prior = np.where(w16 > 0.05, p16, C).astype(np.float32)
hh = pick(Cr, G, prior, 100.0, maxd=3.0); Sm = np.isfinite(hh) & v; hm = np.where(Sm, ndi.median_filter(np.where(Sm, hh, prior), 3), np.nan)
h4, w4 = nconv(hm, Sm, 4.0); h16, w16 = nconv(hm, Sm, 16.0); h48, w48 = nconv(hm, Sm, 48.0)
hs = np.where(w4 > 0.3, h4, np.where(w16 > 0.05, h16, np.where(w48 > 0.01, h48, C))); hs2 = ndi.gaussian_filter(hs, 3.0); hs = np.where(w4 > 0.6, hs, hs2).astype(np.float32)
gwin = graft[win]; gww = np.where(gwin, np.clip(gw[win], 0, 1), 0).astype(np.float32); off = (hs - C) * gww
print('interface found on %.1f %% of the graft (%.1f %% of the window) ; shift of the graft towards the interface, voxels pct 1/5/50/95/99 %s' % (100 * Sm[gwin].mean(), 100 * Sm[v].mean(), np.percentile((hs - C)[gwin], [1, 5, 50, 95, 99]).round(2)))
Qn = Q.copy(); Qn[(slice(None),) + win] = np.where(gwin[None], P - off[None] * N, q); sup = g['support'].copy(); sup[win] = np.where(gwin & (gww >= 1), Sm, sup[win])
# air gap above the interface (number of consecutive air planes, up to 20), on the window
pos = np.clip(np.round(np.where(gwin, hs, C)).astype(int), 0, D - 1); air = G < 92.0; gap = np.zeros((h, wd), np.uint8); run = np.ones((h, wd), bool)
for j in range(1, 21):
    k = np.clip(pos - j, 0, D - 1); a_ = np.take_along_axis(air, k[None], 0)[0] & (pos - j >= 0); run &= a_; gap += run
np.savez_compressed(out, Q=Qn, valid=valid, support=sup, src=g['src'], kind=g['kind'], srcx=g['srcx'], srcy=g['srcy'], pad=0, graft4_measured=np.pad(Sm & gwin, ((y0, H - y1), (x0, W - x1))), graft4_airgap=np.pad(np.where(gwin, gap, 0), ((y0, H - y1), (x0, W - x1))), snap4_window=np.array([y0, y1, x0, x1]), **carry)
np.savez_compressed(out.replace('_geom.npz', '_snapwin.npz'), air_gap=gap, hs=hs, measured=Sm, window=np.array([y0, y1, x0, x1]))
print('SNAP_DONE', out, 'graft measured %.2f mm2 of %.2f ; with an air gap >= 3 voxels %.2f mm2' % ((Sm & gwin).sum() * 9.362e-3 ** 2, gwin.sum() * 9.362e-3 ** 2, (Sm & gwin & (gap >= 3)).sum() * 9.362e-3 ** 2))
