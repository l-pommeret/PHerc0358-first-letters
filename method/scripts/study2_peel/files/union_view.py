import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
T = '/dev/shm/pommeret_fable0358_2/'
A = np.load(T + 'surfink_Bp_thick_reverse.npy', mmap_mode='r'); peel = np.load(T + 'Bp_peel.npz'); hs = peel['heights']
ids = list(map(int, sys.argv[1].split(','))); out = sys.argv[2]
H, W = A.shape[1:]; rgb = np.full((H, W, 3), 170, np.uint8)
import colorsys
for n, i in enumerate(ids):
    v = np.asarray(A[i - 1]).astype(np.float32); f = np.isfinite(v)
    t = 1 - np.clip((np.nan_to_num(v) - .2) / .45, 0, 1)
    col = np.array(colorsys.hsv_to_rgb(n / len(ids), 0.35, 1.0))
    rgb[f] = (t[f, None] * col[None] * 255).astype(np.uint8)
    ys, xs = np.nonzero(f); print(i, 'centroid', int(ys.mean()), int(xs.mean()), 'mean k', round(float(np.nanmean(hs[i - 1].astype(np.float32))), 1), 'px', int(f.sum()))
Image.fromarray(rgb).save(out)
