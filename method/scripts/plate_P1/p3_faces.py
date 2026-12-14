"""p3_faces.py : right-facing (+a) air->papyrus interfaces of the rising limb as a multi-layer height field a_k(b, c);
connected components by continuity (|da| <= tol between 4-neighbours in (b, c)); which components carry the X3 surface."""
import sys, numpy as np, numba
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
D = '/dev/shm/pommeret_fable0358_plaque/'
FV = np.load(D + 'FV.npy', mmap_mode='r'); A0, A1, B0, B1, C0, C1 = np.load(D + 'FV_box.npy')
bl, bh, cl, ch, al, ah = 40, 420, -470, 250, -700, -150
vol = np.asarray(FV[(cl - C0):(ch - C0), (bl - B0):(bh - B0), (al - A0):(ah - A0)]).astype(np.float32)
vol = ndi.gaussian_filter(vol, (1.0, 1.0, 0))  # lateral smoothing only (c, b)
THR, AIR = 100., 92.
@numba.njit(cache=True)
def crossings(vol, THR, AIR, K):
    nc, nb, na = vol.shape; out = np.full((nc, nb, K), np.nan, np.float32); cnt = np.zeros((nc, nb), np.int32)
    for i in range(nc):
        for j in range(nb):
            k = 0
            for x in range(na - 3, 1, -1):
                # going from +a (air) towards -a: voxel x is papyrus, x+1 and x+2 are air
                if vol[i, j, x] >= THR and vol[i, j, x + 1] < THR and vol[i, j, x + 1] < AIR + 8 and vol[i, j, x + 2] < AIR:
                    f = (THR - vol[i, j, x + 1]) / (vol[i, j, x] - vol[i, j, x + 1])
                    if k < K: out[i, j, k] = x + 1 - f; k += 1
            cnt[i, j] = k
    return out, cnt
K = 24; cr, cnt = crossings(vol, THR, AIR, K); print('crossings per column: mean', cnt.mean(), 'max', cnt.max())
@numba.njit(cache=True)
def find(par, i):
    while par[i] != i:
        par[i] = par[par[i]]; i = par[i]
    return i
@numba.njit(cache=True)
def components(cr, cnt, tol):
    nc, nb, K = cr.shape; par = np.arange(nc * nb * K)
    for i in range(nc):
        for j in range(nb):
            for k in range(cnt[i, j]):
                v = cr[i, j, k]
                for di, dj in ((1, 0), (0, 1)):
                    ii, jj = i + di, j + dj
                    if ii >= nc or jj >= nb: continue
                    for kk in range(cnt[ii, jj]):
                        if abs(cr[ii, jj, kk] - v) <= tol:
                            r1 = find(par, (i * nb + j) * K + k); r2 = find(par, (ii * nb + jj) * K + kk)
                            if r1 != r2: par[r2] = r1
    lab = np.full((nc, nb, K), -1, np.int64)
    for i in range(nc):
        for j in range(nb):
            for k in range(cnt[i, j]): lab[i, j, k] = find(par, (i * nb + j) * K + k)
    return lab
tol = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
lab = components(cr, cnt, tol)
u, inv, counts = np.unique(lab[lab >= 0], return_inverse=True, return_counts=True)
lab2 = np.full(lab.shape, -1, np.int32); lab2[lab >= 0] = inv
order = np.argsort(-counts); print('components', len(u), 'largest', counts[order[:12]])
np.savez_compressed(D + 'faces_a_tol%.1f.npz' % tol, cr=cr + al, cnt=cnt, lab=lab2, counts=counts, box=np.array([bl, bh, cl, ch, al, ah]))
# X3 surface points -> nearest crossing
g = np.load(D + 'X3_abc.npz'); a, b, c, plate, sup, src = g['a'], g['b'], g['c'], g['plate'], g['sup'], g['src']
sel = (b > bl + 1) & (b < bh - 2) & (c > cl + 1) & (c < ch - 2) & sup
ci = np.round(c[sel] - cl).astype(int); bi = np.round(b[sel] - bl).astype(int); aa = a[sel]
d = np.abs(cr[ci, bi] + al - aa[:, None]); d[np.isnan(d)] = 99; k = d.argmin(1); dm = d.min(1); L = lab2[ci, bi, k]; ok = dm < 2.0
print('X3 supported points in box', sel.sum(), 'matched within 2 vox', ok.mean())
for nm, m in [('W5 not plate', (src[sel] == 1) & ~plate[sel]), ('flank not plate', (src[sel] == 2) & ~plate[sel]), ('plate', plate[sel])]:
    mm = m & ok; uu, cc = np.unique(L[mm], return_counts=True); o = np.argsort(-cc)[:6]
    print(nm, mm.sum(), [(int(uu[i]), int(cc[i]), int(counts[uu[i]])) for i in o])
np.savez_compressed(D + 'x3_on_faces_tol%.1f.npz' % tol, ci=ci, bi=bi, L=np.where(ok, L, -1), plate=plate[sel], src=src[sel])
