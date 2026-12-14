"""Local CT volume access: Vol(path) -> sample(points zyx (...,3)) with trilinear interpolation."""
import numpy as np
from scipy import ndimage as ndi
class Vol:
    def __init__(self, path, mm=True):
        self.a = np.load(path, mmap_mode='r' if mm else None); self.o = np.load(path.replace('.npy', '_origin.npy')).astype(np.float64)
    def sample(self, pts, order=1):
        p = np.asarray(pts, np.float32) - self.o.astype(np.float32); sh = p.shape[:-1]; p = p.reshape(-1, 3)
        lo = np.maximum(np.floor(p.min(0)).astype(int) - 2, 0); hi = np.minimum(np.ceil(p.max(0)).astype(int) + 3, self.a.shape)
        if np.any(hi <= lo): return np.zeros(sh, np.float32)
        blk = np.asarray(self.a[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
        return ndi.map_coordinates(blk, (p - lo).T, order=order, mode='constant', cval=0, prefilter=False, output=np.float32).reshape(sh)
