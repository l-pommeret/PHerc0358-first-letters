"""snap_flat.py THICK.npy THICK_geom.npz OUT_PREFIX : re-centre a thin slab rendered on the flattened mesh onto the air->papyrus
interface nearest to the mesh (the mesh already is that surface at 12-px sampling); writes 25-plane stack + geometry (Q = 3D positions)."""
import sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts')
from snaplib import crossings, pick, recentre
from scipy import ndimage as ndi
st = np.load(sys.argv[1]); tg = np.load(sys.argv[2]); out = sys.argv[3]; D, H, W = st.shape; C0 = D // 2; valid = tg['valid']
G = np.empty(st.shape, np.float32)
for k in range(D): G[k] = ndi.gaussian_filter(st[k].astype(np.float32), 1.5)
C = crossings(G, 100.0, 92.0, 2)
def nconv(h, m, sig):
    a_ = ndi.gaussian_filter(np.where(m, h, 0).astype(np.float32), sig); b_ = ndi.gaussian_filter(m.astype(np.float32), sig); return a_ / np.maximum(b_, 1e-6), b_
prior = np.full((H, W), float(C0), np.float32)
h = pick(C, G, prior, 100.0, maxd=5.0); f = np.isfinite(h) & valid
p16, w16 = nconv(h, f, 16.0); prior = np.where(w16 > 0.05, p16, C0).astype(np.float32)
h = pick(C, G, prior, 100.0, maxd=3.0); S = np.isfinite(h) & valid
hm = np.where(S, ndi.median_filter(np.where(S, h, prior), 3), np.nan)
h4, w4 = nconv(hm, S, 4.0); h16, w16 = nconv(hm, S, 16.0); h48, w48 = nconv(hm, S, 48.0)
hs = np.where(w4 > 0.3, h4, np.where(w16 > 0.05, h16, np.where(w48 > 0.01, h48, C0))); hs2 = ndi.gaussian_filter(hs, 3.0); hs = np.where(w4 > 0.6, hs, hs2).astype(np.float32)
print('support frac of valid', float(S[valid].mean()), 'support mm2', S.sum() * 9.362e-3 ** 2, 'h-centre quantiles', np.percentile((hs - C0)[valid], [1, 5, 50, 95, 99]))
stack = recentre(st, hs, 12); stack[:, ~valid] = 0; stack[(stack == 0) & valid[None]] = 1
np.save(out + '_stack.npy', stack)
P = tg['P'].astype(np.float32); N = tg['N'].astype(np.float32); Q = P - (hs - C0)[None] * N
np.savez_compressed(out + '_geom.npz', Q=Q.astype(np.float32), N=N.astype(np.float16), hs=hs, valid=valid, support=S)
