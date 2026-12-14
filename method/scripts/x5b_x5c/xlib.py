"""xlib.py : shared helpers for the joined surface (W5 + hinge strip + flank) and its final mesh. 1 px = 1 voxel = 9.362 um."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
B = os.environ.get('X5B_BASE', '/dev/shm/pommeret_fable0358_x5b').rstrip('/') + '/'      # X5B_BASE: working directory of a variant (x5c/)
PO = '/workdir/pommeret/ink0306/prix_out/'
UM = 9.362; MM = UM / 1000


def L(tag, root=B):
    return np.load(root + 'maps/%s.npz' % tag)['array'].astype(np.float32)


def geom(tag):
    """3D positions (zyx), normals, valid of a chart: from the mesh-derived chart if it exists, else from the snapped geometry."""
    p = B + 'keep/%s_meshchart.npz' % tag
    if os.path.exists(p):
        g = np.load(p); return g['P'].astype(np.float32), g['N'].astype(np.float32), g['valid']
    g = np.load(B + 'keep/%s_geom.npz' % tag); return g['Q'].astype(np.float32), g['N'].astype(np.float32), g['valid']


class Locator:
    """3D nearest-neighbour correspondence: points of another chart -> pixels of this chart."""
    def __init__(self, P, valid, st=2):
        from scipy.spatial import cKDTree
        self.st = st; s = (slice(None, None, st), slice(None, None, st)); v = valid[s]; self.ys, self.xs = np.nonzero(v)
        self.tree = cKDTree(P[(slice(None),) + s][:, self.ys, self.xs].T)
    def locate(self, pts_zyx):
        d, k = self.tree.query(pts_zyx, workers=8); return self.ys[k] * self.st, self.xs[k] * self.st, d


def transport(src_map, srcQ, srcValid, P, valid, st=1, maxd=3.0, sst=2):
    """resample a map defined on another chart (positions srcQ) onto this chart, by 3D nearest neighbour (for comparison only).
    The source is taken every sst pixels (tree four times smaller), the target every st pixels."""
    from scipy.spatial import cKDTree
    m = srcValid & np.isfinite(src_map); ys, xs = np.nonzero(m[::sst, ::sst]); ys *= sst; xs *= sst; tree = cKDTree(srcQ[:, ys, xs].T)
    out = np.full(valid.shape, np.nan, np.float32); ty, tx = np.nonzero(valid[::st, ::st]); ty *= st; tx *= st
    d, k = tree.query(P[:, ty, tx].T, workers=8, distance_upper_bound=maxd); ok = np.isfinite(d); out[ty[ok], tx[ok]] = src_map[ys[k[ok]], xs[k[ok]]]
    return out
