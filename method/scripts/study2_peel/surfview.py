"""surfview.py TAG face OUT.png id1,id2,... [lo hi] : tone-mapped ink maps of peeled surfaces (grey = not on surface)."""
import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
T = '/dev/shm/pommeret_fable0358_2/'
tag, face, out = sys.argv[1:4]; ids = list(map(int, sys.argv[4].split(','))); lo, hi = (float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (.2, .65)
cols = int(sys.argv[7]) if len(sys.argv) > 7 else 2
A = np.load(T + f'surfink_{tag}_{face}.npy', mmap_mode='r'); ims = []
for i in ids:
    v = np.asarray(A[i - 1]).astype(np.float32); f = np.isfinite(v)
    t = (255 * (1 - np.clip((np.nan_to_num(v) - lo) / (hi - lo), 0, 1))).astype(np.uint8); t[~f] = 170; ims.append(t)
H, W = ims[0].shape; c = min(cols, len(ims)); r = (len(ims) + c - 1) // c
canvas = np.full((r * (H + 6), c * (W + 6)), 90, np.uint8)
for k, im in enumerate(ims):
    a, b = divmod(k, c); canvas[a * (H + 6):a * (H + 6) + H, b * (W + 6):b * (W + 6) + W] = im
Image.fromarray(canvas).save(out); print(canvas.shape)
