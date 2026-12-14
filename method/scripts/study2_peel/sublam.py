import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
from PIL import Image
T = '/dev/shm/pommeret_fable0358_2/'; O = '/workdir/pommeret/ink0306/prix_out/fable0358_2/view/'
S = '/workdir/pommeret/ink0306/prix_out/siteb0358_sol/'
valid = np.load(S + 'ink/B_patch/valid.npz')['array']
ink = np.load(T + 'cons0_mean.npy')
st = np.load(T + 'Bp_snapstack.npy', mmap_mode='r')
deep = np.asarray(st[19:25]).astype(np.float32).mean(0)
shal = np.asarray(st[15:18]).astype(np.float32).mean(0)
front = np.asarray(st[2:8]).astype(np.float32).mean(0)
def n8(a, lo, hi): 
    t = (255 * np.clip((a - lo) / (hi - lo), 0, 1)).astype(np.uint8); t[~valid] = 128; return t
y0, y1, x0, x1 = 700, 2500, 300, 3000
tiles = [255 - n8(ink, .12, .55), n8(ndi.gaussian_filter(deep, 3), 50, 150), n8(ndi.gaussian_filter(shal, 3), 80, 160), n8(ndi.gaussian_filter(front, 3), 40, 140)]
tiles = [t[y0:y1:2, x0:x1:2] for t in tiles]
H, W = tiles[0].shape
canvas = np.full((2 * (H + 4), 2 * (W + 4)), 255, np.uint8)
for i, t in enumerate(tiles):
    a, b = divmod(i, 2); canvas[a * (H + 4):a * (H + 4) + H, b * (W + 4):b * (W + 4) + W] = t
Image.fromarray(canvas).save(O + 'sublam.png'); print(canvas.shape)
v = valid
for nm, f in [('deep', deep), ('shal', shal), ('front', front)]:
    g = ndi.gaussian_filter(f, 8)
    print(nm, 'corr with ink (smoothed 8)', float(np.corrcoef(g[v][::7], ndi.gaussian_filter(ink, 8)[v][::7])[0, 1]))
