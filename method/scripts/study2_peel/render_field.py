"""render_field.py CHART.npz OUT.npy [--half 48] : thick slab around an explicit chart (P, N, valid at 1 px/voxel); plane half = chart."""
import sys, os, argparse
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']: os.environ[k] = '4'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import ndimage as ndi
from ct import load, guard, STATS
ap = argparse.ArgumentParser(); ap.add_argument('chart'); ap.add_argument('out'); ap.add_argument('--half', type=int, default=48); a = ap.parse_args()
g = np.load(a.chart); P = g['P'].astype(np.float32); N = g['N'].astype(np.float32); valid = g['valid']; H, W = valid.shape; C = a.half; nplane = 2 * C + 1
out = np.lib.format.open_memmap(a.out, mode='w+', dtype='u1', shape=(nplane, H, W)); B = 256
for r0 in range(0, H, B):
    for c0 in range(0, W, B):
        sl = (slice(r0, min(H, r0 + B)), slice(c0, min(W, c0 + B))); v = valid[sl]
        if not v.any(): continue
        pb = P[(slice(None),) + sl]; nn = N[(slice(None),) + sl]
        corners = np.stack([pb - C * nn, pb + C * nn]); coords = corners.transpose(1, 0, 2, 3)[:, np.broadcast_to(v, (2,) + v.shape)]
        lo = np.floor(coords.min(1) - 3).astype(int); hi = np.ceil(coords.max(1) + 4).astype(int)
        if np.prod(hi - lo) > 3e9: print('skip huge block', r0, c0, flush=True); continue
        blk = load(lo, hi, quiet=True)
        for i in range(nplane):
            pts = pb - (i - C) * nn - lo[:, None, None]
            vals = ndi.map_coordinates(blk, pts, order=1, mode='constant', cval=0, prefilter=False); vals[~v] = 0
            out[i, sl[0], sl[1]] = np.clip(vals + .5, 0, 255).astype('u1')
    print('ROW_DONE', r0, '/', H, flush=True); guard()
out.flush(); print('RENDER_DONE', a.out, STATS, flush=True)
