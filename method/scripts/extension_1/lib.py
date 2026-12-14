"""lib.py : common helpers (mesh loading, CT sections)."""
import sys, os
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']: os.environ.setdefault(k, '4')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, tifffile
from scipy import ndimage as ndi
T0 = '/dev/shm/pommeret_fable0358_deroule'; OUT = '/workdir/pommeret/ink0306/prix_out/fable0358_deroule'
X5B = '/workdir/pommeret/ink0306/prix_out/fable0358_x5b/sauve_shm/surfaces/PHerc0358_siteB_X5b.tifxyz'
X5 = '/workdir/pommeret/ink0306/prix_out/fable0358_x5/surfaces/PHerc0358_siteB_X5.tifxyz'
MM = 9.362e-3; MM2 = MM * MM

def load_tifxyz(d):
    """returns P (3,h,w) in zyx order (float32, nan where invalid) at the node grid (step 4 px of the chart)."""
    x = tifffile.imread(f'{d}/x.tif').astype(np.float32); y = tifffile.imread(f'{d}/y.tif').astype(np.float32); z = tifffile.imread(f'{d}/z.tif').astype(np.float32)
    bad = (x <= 0) | (y <= 0) | (z <= 0) | ~np.isfinite(x)
    P = np.stack([z, y, x]); P[:, bad] = np.nan
    return P

def sample_points(pts, order=1, tile=None):
    """pts (3,N) zyx float -> CT values (float32). Loads the bounding box in pieces of at most ~400^3 by sorting points into coarse cells."""
    import ct
    pts = np.asarray(pts, np.float32); N = pts.shape[1]; out = np.zeros(N, np.float32)
    cell = (pts // 384).astype(np.int64); key = cell[0] * 1000003 + cell[1] * 1009 + cell[2]
    order_ = np.argsort(key, kind='stable'); ks = key[order_]; b = np.r_[0, np.nonzero(np.diff(ks))[0] + 1, N]
    for a, e in zip(b[:-1], b[1:]):
        idx = order_[a:e]; p = pts[:, idx]; lo = np.floor(p.min(1)).astype(int) - 2; hi = np.ceil(p.max(1)).astype(int) + 3; lo = np.maximum(lo, 0)
        v = ct.load(lo, hi, quiet=True)
        out[idx] = ndi.map_coordinates(v, p - lo[:, None].astype(np.float32), order=order, mode='constant', cval=0, prefilter=False, output=np.float32)
    return out

def plane_section(O, u, v, nu, nv, step=1.0):
    """image[a, b] = CT(O + b*step*u + a*step*v), a in [0,nv), b in [0,nu). O,u,v zyx."""
    O = np.asarray(O, np.float32); u = np.asarray(u, np.float32); v = np.asarray(v, np.float32)
    aa, bb = np.meshgrid(np.arange(nv, dtype=np.float32), np.arange(nu, dtype=np.float32), indexing='ij')
    pts = O[:, None] + u[:, None] * (bb.ravel() * step)[None] + v[:, None] * (aa.ravel() * step)[None]
    return sample_points(pts).reshape(nv, nu)

def project_mesh(P, O, u, v, step=1.0, thick=1.0):
    """mesh nodes P (3,h,w) within `thick` voxels of the plane -> (a, b, i, j) image coordinates + node indices."""
    n = np.cross(u, v); n /= np.linalg.norm(n); f = np.isfinite(P[0]); ii, jj = np.nonzero(f); q = P[:, f] - np.asarray(O, np.float32)[:, None]
    d = n @ q; m = np.abs(d) < thick
    return (v @ q[:, m]) / step, (u @ q[:, m]) / step, ii[m], jj[m]
