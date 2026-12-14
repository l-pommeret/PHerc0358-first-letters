"""w6lib.py : shared helpers for the final surface W6 (chart computed from the tifxyz mesh; 1 px = 1 voxel = 9.362 um)."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
B = '/workdir/pommeret/ink0306/prix_out/fable0358_finale/'
NAME = 'PHerc0358_siteB_W6'
UM = 9.362; MM = UM / 1000


def L(tag, root=B):
    return np.load(root + 'maps/%s.npz' % tag)['array'].astype(np.float32)


def geom():
    g = np.load(B + 'keep/W6_meshchart.npz'); return g['P'].astype(np.float32), g['N'].astype(np.float32), g['valid']


class Locator:
    """3D nearest-neighbour correspondence: points of another chart -> pixels of this chart."""
    def __init__(self, P, valid, st=2):
        from scipy.spatial import cKDTree
        self.st = st; s = (slice(None, None, st), slice(None, None, st)); v = valid[s]; self.ys, self.xs = np.nonzero(v)
        self.tree = cKDTree(P[(slice(None),) + s][:, self.ys, self.xs].T)
    def locate(self, pts_zyx):
        d, k = self.tree.query(pts_zyx); return self.ys[k] * self.st, self.xs[k] * self.st, d


def transport(src_map, srcQ, srcValid, P, valid, st=1, maxd=2.5):
    """resample a map defined on another chart (positions srcQ) onto this chart, by 3D nearest neighbour (for comparison only)."""
    from scipy.spatial import cKDTree
    ys, xs = np.nonzero(srcValid & np.isfinite(src_map)); tree = cKDTree(srcQ[:, ys, xs].T)
    out = np.full(valid.shape, np.nan, np.float32); ty, tx = np.nonzero(valid[::st, ::st]); ty *= st; tx *= st
    d, k = tree.query(P[:, ty, tx].T, workers=8); ok = d < maxd; out[ty[ok], tx[ok]] = src_map[ys[k[ok]], xs[k[ok]]]
    return out
