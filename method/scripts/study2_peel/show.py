"""show.py OUT.png map1.npz [map2.npz ...] [--ds 2] [--crop y0,y1,x0,x1] [--lo .25 --hi .75] : side-by-side tone-mapped maps."""
import sys, argparse, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('maps', nargs='+'); ap.add_argument('--ds', type=int, default=2)
ap.add_argument('--crop'); ap.add_argument('--lo', type=float, default=.25); ap.add_argument('--hi', type=float, default=.75); ap.add_argument('--cols', type=int, default=2)
a = ap.parse_args()
ims = []
for m in a.maps:
    if m.endswith('.png'):
        x = np.asarray(Image.open(m).convert('L')); 
        if a.crop: y0, y1, x0, x1 = map(int, a.crop.split(',')); x = x[y0:y1, x0:x1]
        ims.append(x[::a.ds, ::a.ds]); continue
    x = np.load(m)['array'].astype(np.float32)
    if a.crop: y0, y1, x0, x1 = map(int, a.crop.split(',')); x = x[y0:y1, x0:x1]
    v = np.isfinite(x); t = np.clip((np.nan_to_num(x) - a.lo) / (a.hi - a.lo), 0, 1); im = (255 * (1 - t)).astype(np.uint8); im[~v] = 200
    im = np.asarray(Image.fromarray(im).resize((im.shape[1] // a.ds, im.shape[0] // a.ds), Image.LANCZOS)); ims.append(im)
H = max(i.shape[0] for i in ims); W = max(i.shape[1] for i in ims); n = len(ims); c = min(a.cols, n); r = (n + c - 1) // c
canvas = np.full((r * (H + 6), c * (W + 6)), 120, np.uint8)
for k, im in enumerate(ims):
    yy, xx = divmod(k, c); canvas[yy * (H + 6):yy * (H + 6) + im.shape[0], xx * (W + 6):xx * (W + 6) + im.shape[1]] = im
Image.fromarray(canvas).save(a.out)
