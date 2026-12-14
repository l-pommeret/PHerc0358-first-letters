"""render_par.py CHART.npz OUT.npy [--half 48] [--proc 8] : thick slab around an explicit chart (P, N, valid at 1 px/voxel);
plane `half` = chart, index increasing INTO the papyrus (towards -N). Parallel over blocks; CT read through the chunk caches."""
import sys, os, argparse
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']: os.environ[k] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import ndimage as ndi
from multiprocessing import Pool
import ct
ap = argparse.ArgumentParser(); ap.add_argument('chart'); ap.add_argument('out'); ap.add_argument('--half', type=int, default=48); ap.add_argument('--proc', type=int, default=8)
ap.add_argument('--pkey', default='P'); a = ap.parse_args()
g = np.load(a.chart); P = g[a.pkey].astype(np.float32); N = g['N'].astype(np.float32); valid = g['valid']; H, W = valid.shape; C = a.half; nplane = 2 * C + 1; B = 160
def work(rc):
    r0, c0 = rc; sl = (slice(r0, min(H, r0 + B)), slice(c0, min(W, c0 + B))); v = valid[sl]
    if not v.any(): return rc, None
    pb = P[(slice(None),) + sl]; nn = N[(slice(None),) + sl]
    corners = np.stack([pb - C * nn, pb + C * nn]); coords = corners.transpose(1, 0, 2, 3)[:, np.broadcast_to(v, (2,) + v.shape)]
    lo = np.floor(coords.min(1) - 3).astype(int); hi = np.ceil(coords.max(1) + 4).astype(int)
    if np.prod(hi - lo) > 2e9: return rc, None
    blk = ct.load(lo, hi, quiet=True); res = np.zeros((nplane,) + v.shape, np.uint8)
    for i in range(nplane):
        pts = pb - (i - C) * nn - lo[:, None, None]
        vals = ndi.map_coordinates(blk, pts, order=1, mode='constant', cval=0, prefilter=False); vals[~v] = 0
        res[i] = np.clip(vals + .5, 0, 255).astype('u1')
    return rc, res
if __name__ == '__main__':
    out = np.lib.format.open_memmap(a.out, mode='w+', dtype='u1', shape=(nplane, H, W))
    jobs = [(r, c) for r in range(0, H, B) for c in range(0, W, B) if valid[r:r + B, c:c + B].any()]
    with Pool(a.proc) as pool:
        for i, (rc, res) in enumerate(pool.imap_unordered(work, jobs, chunksize=1)):
            if res is not None: out[:, rc[0]:rc[0] + res.shape[1], rc[1]:rc[1] + res.shape[2]] = res
            if i % 40 == 0: print('BLOCK', i, '/', len(jobs), flush=True)
    out.flush(); print('RENDER_DONE', a.out, flush=True)
