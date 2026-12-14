"""p8_view.py TAG [y0 y1 x0 x1 [zoom]] : montage of readers / controls / CT / support on the chart of TAG (white = 0.20, black = 0.70)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
T = sys.argv[1]; D = '/dev/shm/pommeret_fable0358_plaque/'; V = '/dev/shm/pommeret_fable0358_plaque/view/'
g = np.load(D + '%s_geom.npz' % T); val = g['valid']; sup = g['support']; H, W = val.shape
win = [int(v) for v in sys.argv[2:6]] if len(sys.argv) >= 6 else [0, H, 0, W]; Z = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5; y0, y1, x0, x1 = win; sl = (slice(y0, y1), slice(x0, x1))
L = lambda t: np.load(D + 'maps/%s_%s.npz' % (T, t))['array'].astype(np.float32)[sl]
aux = np.load(D + '%s_aux.npz' % T); st = np.load(D + '%s_stack.npy' % T, mmap_mode='r')
def tone(m, v): 
    im = np.clip((np.nan_to_num(m, nan=0.2) - 0.2) / 0.5, 0, 1); rgb = np.repeat((255 - im * 255).astype(np.uint8)[:, :, None], 3, 2); rgb[~v] = (205, 210, 225); return rgb
v = val[sl]; panels = []
for nm, t in [('RV3 consensus', 'cons_rv3tta'), ('RV3 single pass', 'rv3_o+00_reverse'), ('control: forward order', 'rv3_o+00_forward'), ('control: shuffled planes', 'rv3_o+00_reverse_shuffle')]:
    if os.path.exists(D + 'maps/%s_%s.npz' % (T, t)): panels.append((nm, tone(L(t), v)))
panels.append(('X3 consensus transported (same 3D points)', tone(aux['x3cons'][sl], v & np.isfinite(aux['x3cons'][sl]))))
ct = np.clip((np.asarray(st[13:15, y0:y1, x0:x1]).mean(0) - 40) / 160 * 255, 0, 255).astype(np.uint8); panels.append(('CT 1-2 voxels under the face', np.repeat(ct[:, :, None], 3, 2)))
gp = aux['gap'][sl]; G = np.zeros(ct.shape + (3,), np.uint8); G[...] = (255, 255, 255); G[v & (gp < 3)] = (240, 150, 60); G[v & (gp < 1.5)] = (200, 40, 40); G[v & ~sup[sl]] = (110, 160, 220); G[~v] = (205, 210, 225)
panels.append(('white: air gap >= 3 vox; orange: 2; red: <= 1; blue: interface not measured', G))
out = []
for nm, im in panels:
    im = Image.fromarray(im).resize((int(im.shape[1] * Z), int(im.shape[0] * Z)), Image.LANCZOS); cv = Image.new('RGB', (im.width, im.height + 18), (255, 255, 255)); cv.paste(im, (0, 18)); ImageDraw.Draw(cv).text((3, 3), nm, fill=(0, 0, 0)); out.append(np.asarray(cv))
n = len(out); ncol = 4 if n > 4 else n; rows = []
for r in range(0, n, ncol):
    row = out[r:r + ncol]
    while len(row) < ncol: row.append(np.full_like(out[0], 255))
    rows.append(np.concatenate(row, 1))
name = V + '%s_view%s.png' % (T, '' if len(sys.argv) < 6 else '_%d_%d_%d_%d' % tuple(win)); Image.fromarray(np.concatenate(rows, 0)).save(name); print(name)
