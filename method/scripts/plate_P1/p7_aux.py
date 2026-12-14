"""p7_aux.py TAG : auxiliary maps on the chart of TAG: air gap above the face (voxels, from the thick slab), X3 consensus transported by 3D nearest
neighbour, mask of what the X3 final mesh already covers, the X3 removed plate, fold coordinates."""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
T = sys.argv[1]; D = '/dev/shm/pommeret_fable0358_plaque/'; PO = '/workdir/pommeret/ink0306/prix_out/'
g = np.load(D + '%s_geom.npz' % T); Q = g['Q']; val = g['valid']; hs = g['hs']; sup = g['support']; st = np.load(D + '%s_thick.npy' % T, mmap_mode='r'); Dn, H, W = st.shape
G = np.stack([ndi.gaussian_filter(np.asarray(st[k]).astype(np.float32), 1.0) for k in range(Dn)])
# air gap: number of planes above the interface (towards lower index) before papyrus (>= 100) is met again
k0 = np.clip(np.floor(hs).astype(int), 0, Dn - 1); gap = np.zeros((H, W), np.float32); alive = np.ones((H, W), bool); yy, xx = np.mgrid[0:H, 0:W]
for d in range(1, Dn):
    k = k0 - d; ok = (k >= 0) & alive; v = G[np.clip(k, 0, Dn - 1), yy, xx]; isair = v < 100
    cont = ok & isair; gap[cont] += 1; alive &= cont | ((d == 1) & ok)   # the plane right above may still be the transition
    if d == 1: alive = ok
    else: alive = cont
gap[~val] = np.nan
# X3 transport
x = np.load(PO + 'fable0358_flanc2/keep/XG_meshchart.npz'); XP = x['P']; XV = x['valid']
def tr_map(arr, m, maxd=3.0, sst=2):
    ys, xs = np.nonzero(m[::sst, ::sst]); ys *= sst; xs *= sst; tree = cKDTree(XP[:, ys, xs].T); ty, tx = np.nonzero(val); d, k = tree.query(Q[:, ty, tx].T, workers=8, distance_upper_bound=maxd)
    out = np.full((H, W), np.nan, np.float32); ok = np.isfinite(d); out[ty[ok], tx[ok]] = arr[ys[k[ok]], xs[k[ok]]]; dd = np.full((H, W), np.nan, np.float32); dd[ty, tx] = d
    return out, dd, (ys, xs, k, ok, ty, tx)
cons = np.load(PO + 'fable0358_flanc2/maps/XG_cons_rv3tta.npz')['array'].astype(np.float32)
x3c, x3d, (ys, xs, k, ok, ty, tx) = tr_map(cons, XV & np.isfinite(cons))
x3y = np.full((H, W), np.nan, np.float32); x3x = np.full((H, W), np.nan, np.float32); x3y[ty[ok], tx[ok]] = ys[k[ok]]; x3x[ty[ok], tx[ok]] = xs[k[ok]]
np.savez_compressed(D + '%s_aux.npz' % T, gap=gap, x3cons=x3c, x3dist=x3d, x3y=x3y, x3x=x3x)
print('gap quantiles (valid&support)', np.nanpercentile(gap[val & sup], [10, 25, 50, 75, 90]), 'frac gap>=3 among valid', np.nanmean(gap[val] >= 3), 'covered by X3 mesh (<=3 vox)', np.isfinite(x3c)[val].mean())
