"""crossings_seam.py STACK.npy OUT.npz [--depth 6] : generalised interface candidates for a lamella face that may be EXPOSED or IN CONTACT.
 class 1 (exposed): air -> papyrus crossing of level 100 with >= 2 voxels of air < 92 before it (as crossings.py);
 class 2 (seam):    local minimum of the profile along k (dark joint between two touching lamellae), at least `depth` grey levels below
                    the maxima of the 4 planes on each side; the candidate is where the profile, going INTO the papyrus (k increasing),
                    first reaches the mid-level between the joint minimum and the following maximum (or level 100 if that is lower).
Stack convention: index increases into the papyrus. Output: y, x, sub (float16), cls (uint8)."""
import sys, os, argparse, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
ap = argparse.ArgumentParser(); ap.add_argument('stack'); ap.add_argument('out'); ap.add_argument('--depth', type=float, default=6.0); a = ap.parse_args()
st = np.load(a.stack, mmap_mode='r'); D, H, W = st.shape; valid = np.asarray(st[D // 2]) > 0
G = np.empty((D, H, W), np.float32)
for k in range(D): G[k] = ndi.gaussian_filter(np.asarray(st[k]).astype(np.float32), 1.5)
Ys, Xs, Ss, Cs = [], [], [], []
T, Tair = 100.0, 92.0
for k in range(3, D):
    c = (G[k - 1] < T) & (G[k] >= T) & (G[k - 2] < Tair) & (G[k - 3] < Tair) & valid
    yy, xx = np.nonzero(c); fr = np.clip((T - G[k - 1][yy, xx]) / np.maximum(G[k][yy, xx] - G[k - 1][yy, xx], 1e-3), 0, 1)
    Ys.append(yy); Xs.append(xx); Ss.append((k - 1) + fr); Cs.append(np.ones(len(yy), np.uint8))
exposed = np.zeros((D, H, W), bool)
for yy, xx, ss in zip(Ys, Xs, Ss): exposed[np.clip(np.round(ss).astype(int), 0, D - 1), yy, xx] = True
n2 = 0
for k in range(4, D - 5):
    left = np.max(G[k - 4:k], axis=0); right = np.max(G[k + 1:k + 5], axis=0); g0 = G[k]
    mn = (g0 < G[k - 1]) & (g0 <= G[k + 1]) & (np.minimum(left, right) - g0 >= a.depth) & valid & (g0 > 60)      # a joint, not an air gap
    yy, xx = np.nonzero(mn)
    if not len(yy): continue
    lev = np.minimum(0.5 * (g0[yy, xx] + right[yy, xx]), np.maximum(T, g0[yy, xx] + 1.0)); pos = np.full(len(yy), np.nan, np.float32)
    prev = g0[yy, xx]
    for j in range(1, 5):
        cur = G[k + j][yy, xx]; hit = np.isnan(pos) & (cur >= lev) & (prev < lev)
        pos[hit] = (k + j - 1) + np.clip((lev[hit] - prev[hit]) / np.maximum(cur[hit] - prev[hit], 1e-3), 0, 1); prev = cur
    ok = np.isfinite(pos)
    # drop seam candidates that duplicate an exposed crossing within 1.5 voxels
    kk = np.clip(np.round(pos[ok]).astype(int), 1, D - 2); dup = exposed[kk, yy[ok], xx[ok]] | exposed[kk - 1, yy[ok], xx[ok]] | exposed[kk + 1, yy[ok], xx[ok]]
    Ys.append(yy[ok][~dup]); Xs.append(xx[ok][~dup]); Ss.append(pos[ok][~dup]); Cs.append(np.full(int((~dup).sum()), 2, np.uint8)); n2 += int((~dup).sum())
y = np.concatenate(Ys).astype(np.uint16); x = np.concatenate(Xs).astype(np.uint16); s = np.concatenate(Ss).astype(np.float16); c = np.concatenate(Cs)
print('candidates', len(y), 'exposed', int((c == 1).sum()), 'seam', n2, flush=True)
np.savez(a.out, y=y, x=x, sub=s, cls=c, shape=np.array([D, H, W]))
