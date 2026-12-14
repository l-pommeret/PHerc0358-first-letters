import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
from scipy import ndimage as ndi
T = '/dev/shm/pommeret_fable0358_2/'; O = '/workdir/pommeret/ink0306/prix_out/fable0358_2/view/'
y0, y1, x0, x1 = map(int, sys.argv[1].split(',')); tag = sys.argv[2]
z = np.load(T + 'Bp_snap.npz'); h = z['h']; found = z['found']; prior = z['prior']
hm = ndi.median_filter(np.where(found, h, prior), 3)
rel = hm - ndi.gaussian_filter(hm, 12)
st = np.load(T + 'Bp_snap_s10.npy', mmap_mode='r')
ink = np.load('/workdir/pommeret/ink0306/prix_out/fable0358_2/maps/Bp_s10_rv3_o+00_reverse.npz')['array'].astype(np.float32)
def n8(a, lo, hi): return (255 * np.clip((a - lo) / (hi - lo), 0, 1)).astype(np.uint8)
tiles = [n8(-rel[y0:y1, x0:x1], -3, 3), 255 - n8(np.nan_to_num(ink[y0:y1, x0:x1]), .25, .75)]
for k in (10, 11, 12, 13, 14, 16):
    tiles.append(n8(np.asarray(st[k, y0:y1, x0:x1]).astype(np.float32), 50, 170))
# mean of planes 12..15 high-pass
m = np.asarray(st[12:16, y0:y1, x0:x1]).astype(np.float32).mean(0)
tiles.append(n8(m - ndi.gaussian_filter(m, 20), -25, 25))
tiles.append(n8(ndi.gaussian_filter(m, 3) - ndi.gaussian_filter(m, 25), -12, 12))
H, W = tiles[0].shape; c = 2; r = (len(tiles) + 1) // 2
canvas = np.full((r * (H + 4), c * (W + 4)), 255, np.uint8)
for i, t in enumerate(tiles):
    a, b = divmod(i, c); canvas[a * (H + 4):a * (H + 4) + H, b * (W + 4):b * (W + 4) + W] = t
Image.fromarray(canvas).save(O + f'relief_{tag}.png'); print(canvas.shape)
