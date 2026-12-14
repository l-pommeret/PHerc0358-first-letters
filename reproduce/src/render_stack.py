"""render_stack.py CHART.npz OUT.npy [--half 12] [--proc 6] [--fetch-only]
CT stack of 2*half+1 planes around a chart (P, N, valid at 1 px/voxel): plane `half` is the mesh surface, the plane index
increases INTO the papyrus (towards -N), one plane per voxel along the normal; trilinear sampling of the native CT.
Then, as in the original chain: pixels outside the mesh are set to 0 and pixels on the mesh that sampled 0 are set to 1.
--fetch-only: download the CT chunks that the stack needs (into $CT_CACHE) and stop.
(Same computation as method/scripts/final_X5/render_par.py followed by the stack fix of x3_chain.sh.)"""
import sys, os, argparse, time
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']: os.environ[k] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import ndimage as ndi
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
import ctcache as ct

ap = argparse.ArgumentParser(); ap.add_argument('chart'); ap.add_argument('out'); ap.add_argument('--half', type=int, default=12); ap.add_argument('--proc', type=int, default=6)
ap.add_argument('--fetch-only', action='store_true'); ap.add_argument('--fetch-threads', type=int, default=24)
a = ap.parse_args()
g = np.load(a.chart); P = g['P'].astype(np.float32); N = g['N'].astype(np.float32); valid = g['valid']; H, W = valid.shape; C = a.half; nplane = 2 * C + 1; B = 160


def bounds(rc):
    r0, c0 = rc; sl = (slice(r0, min(H, r0 + B)), slice(c0, min(W, c0 + B))); v = valid[sl]
    pb = P[(slice(None),) + sl]; nn = N[(slice(None),) + sl]
    corners = np.stack([pb - C * nn, pb + C * nn]); coords = corners.transpose(1, 0, 2, 3)[:, np.broadcast_to(v, (2,) + v.shape)]
    lo = np.floor(coords.min(1) - 3).astype(int); hi = np.ceil(coords.max(1) + 4).astype(int)
    return sl, v, pb, nn, lo, hi


def work(rc):
    sl, v, pb, nn, lo, hi = bounds(rc)
    if np.prod(hi - lo) > 2e9: return rc, None
    blk = ct.load(lo, hi, quiet=True); res = np.zeros((nplane,) + v.shape, np.uint8)
    for i in range(nplane):
        pts = pb - (i - C) * nn - lo[:, None, None]
        vals = ndi.map_coordinates(blk, pts, order=1, mode='constant', cval=0, prefilter=False); vals[~v] = 0
        res[i] = np.clip(vals + .5, 0, 255).astype('u1')
    return rc, res


if __name__ == '__main__':
    jobs = [(r, c) for r in range(0, H, B) for c in range(0, W, B) if valid[r:r + B, c:c + B].any()]
    if a.fetch_only:
        keys = set()
        for rc in jobs:
            lo, hi = bounds(rc)[4:]
            if np.prod(hi - lo) > 2e9: continue
            keys |= {(z, y, x) for z in range(lo[0] // ct.CH, (hi[0] - 1) // ct.CH + 1) for y in range(lo[1] // ct.CH, (hi[1] - 1) // ct.CH + 1)
                     for x in range(lo[2] // ct.CH, (hi[2] - 1) // ct.CH + 1) if min(z, y, x) >= 0}
        keys = sorted(keys); t0 = time.time(); print('CT chunks needed:', len(keys), '(%.1f GiB at most)' % (len(keys) * ct.CH ** 3 / 2 ** 30), flush=True)
        with ThreadPoolExecutor(a.fetch_threads) as ex:
            for i, _ in enumerate(ex.map(ct.ensure, keys)):
                if i % 200 == 0 or i == len(keys) - 1: print('CT_FETCH %d / %d' % (i + 1, len(keys)), ct.STATS, '%.0fs' % (time.time() - t0), flush=True)
        with open(os.path.splitext(a.out)[0] + '_ct_chunks.txt', 'w') as f: f.write('\n'.join('%d/%d/%d' % k for k in keys) + '\n')
        print('FETCH_DONE', ct.STATS, flush=True); sys.exit(0)
    out = np.lib.format.open_memmap(a.out, mode='w+', dtype='u1', shape=(nplane, H, W))
    with Pool(a.proc) as pool:
        for i, (rc, res) in enumerate(pool.imap_unordered(work, jobs, chunksize=1)):
            if res is not None: out[:, rc[0]:rc[0] + res.shape[1], rc[1]:rc[1] + res.shape[2]] = res
            if i % 40 == 0: print('BLOCK', i, '/', len(jobs), flush=True)
    out.flush(); del out
    st = np.load(a.out, mmap_mode='r+')
    for i in range(st.shape[0]):
        x = np.array(st[i]); x[~valid] = 0; x[(x == 0) & valid] = 1; st[i] = x
    st.flush(); print('RENDER_DONE', a.out, st.shape, 'valid px', int(valid.sum()), flush=True)
