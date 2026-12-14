import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
T = '/dev/shm/pommeret_fable0358_2/'; O = '/workdir/pommeret/ink0306/prix_out/fable0358_2/view/'
src = sys.argv[1]; y0, y1, x0, x1 = map(int, sys.argv[2].split(',')); tag = sys.argv[3]; zoom = int(sys.argv[4]); planes = list(map(int, sys.argv[5].split(',')))
lo, hi = (float(sys.argv[6]), float(sys.argv[7])) if len(sys.argv) > 7 else (50, 170)
st = np.load(T + src, mmap_mode='r')
tiles = []
for k in planes:
    a = np.asarray(st[k, y0:y1, x0:x1]).astype(np.float32)
    a = (255 * np.clip((a - lo) / (hi - lo), 0, 1)).astype(np.uint8)
    tiles.append(np.asarray(Image.fromarray(a).resize((a.shape[1] * zoom, a.shape[0] * zoom), Image.BICUBIC)))
H, W = tiles[0].shape; c = int(sys.argv[8]) if len(sys.argv) > 8 else 2; r = (len(tiles) + c - 1) // c
canvas = np.full((r * (H + 4), c * (W + 4)), 255, np.uint8)
for i, t in enumerate(tiles):
    a, b = divmod(i, c); canvas[a * (H + 4):a * (H + 4) + H, b * (W + 4):b * (W + 4) + W] = t
Image.fromarray(canvas).save(O + f'zoom_{tag}.png'); print(canvas.shape)
