"""zoom.py STACK.npy y0,y1,x0,x1 OUT.png planes(lo:hi,...) [scale=2] : zoomed mosaics of planes for visual inspection."""
import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
st = np.load(sys.argv[1], mmap_mode='r'); y0, y1, x0, x1 = map(int, sys.argv[2].split(',')); out = sys.argv[3]
specs = sys.argv[4].split(','); sc = float(sys.argv[5]) if len(sys.argv) > 5 else 2
tiles = []
for s in specs:
    k, lo, hi = s.split(':'); a = np.asarray(st[int(k), y0:y1, x0:x1]).astype(np.float32)
    t = (255 * np.clip((a - float(lo)) / (float(hi) - float(lo)), 0, 1)).astype(np.uint8)
    tiles.append(np.pad(t, ((0, 0), (0, 4)), constant_values=255))
im = Image.fromarray(np.concatenate(tiles, 1)); im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS); im.save(out); print(im.size)
