"""frame_vol.py OUT.npy s0,s1 t0,t1 v0,v1 [workers=6] : resample the native CT into the frame of the F1 row section
(axes: v along c, t along -n (air side of F1 = negative t), s along d (towards the left of the F1 image)); array index [v - v0, t - t0, s - s0]."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from scipy import ndimage as ndi
T = '/dev/shm/pommeret_fable0358_3/'
out = sys.argv[1]; s0, s1 = map(int, sys.argv[2].split(',')); t0, t1 = map(int, sys.argv[3].split(',')); v0, v1 = map(int, sys.argv[4].split(',')); nw = int(sys.argv[5]) if len(sys.argv) > 5 else 6
fr = np.load(T + 'wt_traces.npz'); p0, d, n, c = (fr[k].astype(np.float64) for k in ('p0', 'd', 'n', 'c'))
shape = (v1 - v0, t1 - t0, s1 - s0); SL = 12
def work(i0):
    from ct import load
    arr = np.load(out, mmap_mode='r+'); vv = np.arange(v0 + i0, min(v0 + i0 + SL, v1), dtype=np.float64); tt = np.arange(t0, t1, dtype=np.float64); ss = np.arange(s0, s1, dtype=np.float64)
    B = 600
    for a0 in range(0, len(tt), B):
        for b0 in range(0, len(ss), B):
            ta = tt[a0:a0 + B]; sb = ss[b0:b0 + B]
            pts = p0[:, None, None, None] + c[:, None, None, None] * vv[None, :, None, None] - n[:, None, None, None] * ta[None, None, :, None] + d[:, None, None, None] * sb[None, None, None, :]
            lo = np.maximum(np.floor(pts.min((1, 2, 3)) - 2).astype(int), 0); hi = np.ceil(pts.max((1, 2, 3)) + 3).astype(int)
            blk = load(lo, hi, quiet=True)
            arr[i0:i0 + len(vv), a0:a0 + len(ta), b0:b0 + len(sb)] = np.clip(ndi.map_coordinates(blk, pts - lo[:, None, None, None], order=1, mode='constant', cval=0, prefilter=False) + .5, 0, 255).astype(np.uint8)
    arr.flush(); return i0
if __name__ == '__main__':
    a = np.lib.format.open_memmap(out, mode='w+', dtype=np.uint8, shape=shape); del a
    np.savez(out.replace('.npy', '_frame.npz'), p0=p0, d=d, n=n, c=c, s0=s0, t0=t0, v0=v0)
    print('shape', shape, 'GiB', np.prod(shape) / 2**30, flush=True)
    with Pool(nw) as pool:
        for k, i0 in enumerate(pool.imap_unordered(work, range(0, shape[0], SL))):
            if k % 10 == 0: print('slab', k, '/', (shape[0] + SL - 1) // SL, flush=True)
    print('FRAME_DONE', flush=True)
