"""x_distview.py TAG OUT.png [SNAPTAG] [ZONEJSON] : working view (half scale): Reader V3 consensus in grey, cells of 8 px stretched by more than 10 % (orange) / 20 % (red),
interface not measured (blue tint), source patch borders ; zone outline if given."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from xlib import *
from metriclib import cells
TAG = sys.argv[1]; out = sys.argv[2]; SNAP = sys.argv[3] if len(sys.argv) > 3 else TAG
P, N, valid = geom(TAG); H, W = valid.shape; cons = np.nan_to_num(L(TAG + '_cons_rv3tta'))[:H, :W]
g = np.load(B + 'keep/%s_geom.npz' % SNAP); S = g['support'][:H, :W]; src = np.load(B + 'keep/%s_labels.npz' % SNAP)['src'][:H, :W]
c = cells(P, valid, 8, 2.0); dev = np.maximum(np.abs(c['lx'] - 1), np.abs(c['ly'] - 1)); dev[~c['valid']] = 0
big = np.kron(dev, np.ones((8, 8), np.float32))[:H, :W]; big = np.pad(big, ((0, H - big.shape[0]), (0, W - big.shape[1])))
t = (255 * (1 - np.clip((cons - .2) / .5, 0, 1))).astype(np.uint8); rgb = np.stack([t, t, t], -1).astype(np.float32)
m = valid & ~S; rgb[m] = rgb[m] * 0.8 + np.array([120, 150, 255]) * 0.2
for k, col in [(2, (170, 255, 170)), (3, (255, 240, 120)), (0, (255, 200, 255))]:
    m = valid & (src == k); rgb[m] = rgb[m] * 0.82 + np.array(col) * 0.18
m = big > .1; rgb[m] = rgb[m] * 0.4 + np.array([255, 150, 0]) * 0.6; m = big > .2; rgb[m] = rgb[m] * 0.3 + np.array([255, 0, 0]) * 0.7
rgb[~valid] = (60, 60, 70); im = Image.fromarray(rgb.astype(np.uint8))
if len(sys.argv) > 4:
    z = json.load(open(sys.argv[4]))['zone']; p = [(float(x), float(y)) for y, x in z['vertices_yx']]; ImageDraw.Draw(im).line(p + [p[0]], fill=(0, 135, 60), width=6)
im = im.resize((W // 2, H // 2), Image.LANCZOS); im.save(out); print('wrote', out, im.size)
