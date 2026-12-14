"""snap_wall.py THICK.npy CHART.npz OUT_PREFIX [maxd1=12] : re-centre a slab rendered on the traced reference chart onto the air->papyrus interface
nearest to the reference (two passes: wide search, smoothed prior, narrow search); 25-plane stack + geometry (Q = 3D positions)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snaplib import crossings, pick, recentre
from flib import gb, nconv
st = np.load(sys.argv[1]); tg = np.load(sys.argv[2]); out = sys.argv[3]; maxd1 = float(sys.argv[4]) if len(sys.argv) > 4 else 12.0
D, H, W = st.shape; C0 = D // 2; valid = tg['valid']
G = np.empty(st.shape, np.float32)
for k in range(D): G[k] = gb(st[k], 1.5)
C = crossings(G, 100.0, 92.0, 2); prior = np.full((H, W), float(C0), np.float32)
h = pick(C, G, prior, 100.0, maxd=maxd1); f = np.isfinite(h) & valid
# robust prior: median then gaussian of the first-pass heights
import cv2
hm = cv2.medianBlur(np.where(f, h, C0).astype(np.float32), 5); p8 = nconv(hm, f, 8.0); w8 = gb(f.astype(np.float32), 8.0); prior = np.where(w8 > 0.08, p8, C0).astype(np.float32)
h = pick(C, G, prior, 100.0, maxd=3.5); S = np.isfinite(h) & valid
hm = np.where(S, cv2.medianBlur(np.where(S, h, prior).astype(np.float32), 3), np.nan)
h4 = nconv(np.nan_to_num(hm), S, 4.0); w4 = gb(S.astype(np.float32), 4.0); h16 = nconv(np.nan_to_num(hm), S, 16.0); w16 = gb(S.astype(np.float32), 16.0)
hs = np.where(w4 > 0.3, h4, np.where(w16 > 0.05, h16, prior)); hs = np.where(w4 > 0.6, hs, gb(hs, 3.0)).astype(np.float32); hs = np.clip(hs, 12, D - 13)
print('support fraction of valid', float(S[valid].mean()), 'support mm2', S.sum() * 9.362e-3 ** 2, 'h - centre quantiles 1/5/50/95/99', np.percentile((hs - C0)[valid], [1, 5, 50, 95, 99]).round(1))
stack = recentre(st, hs, 12); stack[:, ~valid] = 0; stack[(stack == 0) & valid[None]] = 1
np.save(out + '_stack.npy', stack)
P = tg['P'].astype(np.float32); N = tg['N'].astype(np.float32); Q = P - (hs - C0)[None] * N
np.savez_compressed(out + '_geom.npz', Q=Q.astype(np.float32), N=N.astype(np.float16), hs=hs, valid=valid, support=S)
