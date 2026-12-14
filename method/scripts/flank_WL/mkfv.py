"""mkfv.py FRAME.npz OUT.npy a0,a1,b0,b1,c0,c1 : CT resampled in the local frame, array index [c - c0, b - b0, a - a0] (trilinear, uint8)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from trace2d import sample
f = np.load(sys.argv[1]); o, tr, tc, n = [f[k].astype(np.float64) for k in ('o', 'tr', 'tc', 'n')]; out = sys.argv[2]; A0, A1, B0, B1, C0, C1 = map(int, sys.argv[3].split(','))
aa, bb = np.meshgrid(np.arange(A0, A1, dtype=np.float32), np.arange(B0, B1, dtype=np.float32), indexing='xy')
base = (aa[..., None] * tr[None, None] + bb[..., None] * n[None, None]).astype(np.float32)
def work(c0):
    cs = np.arange(c0, min(c0 + 24, C1)); res = np.zeros((len(cs),) + aa.shape, np.uint8)
    pts = base[None] + (o[None, None, None] + cs[:, None, None, None] * tc[None, None, None]).astype(np.float32)
    v, _ = sample(pts); return c0, np.clip(v + .5, 0, 255).astype(np.uint8)
if __name__ == '__main__':
    arr = np.lib.format.open_memmap(out, mode='w+', dtype='u1', shape=(C1 - C0, B1 - B0, A1 - A0))
    with Pool(8) as pool:
        for c0, res in pool.imap_unordered(work, range(C0, C1, 24)):
            arr[c0 - C0:c0 - C0 + len(res)] = res; print('c', c0, flush=True)
    arr.flush(); np.savez(out.replace('.npy', '_frame.npz'), o=o, tr=tr, tc=tc, n=n, box=np.array([A0, A1, B0, B1, C0, C1])); print('FV_DONE')
