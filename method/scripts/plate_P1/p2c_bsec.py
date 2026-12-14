"""p2c_bsec.py zoom b0 [b1...] : sections at constant b (horizontal = a, vertical = c downwards), raw | overlay."""
import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
from scipy import ndimage as ndi
D = '/dev/shm/pommeret_fable0358_plaque/'; V = '/dev/shm/pommeret_fable0358_plaque/view/'
FV = np.load(D + 'FV.npy', mmap_mode='r'); A0, A1, B0, B1, C0, C1 = np.load(D + 'FV_box.npy')
g = np.load(D + 'X3_abc.npz'); a, b, c, plate, sup, src = g['a'], g['b'], g['c'], g['plate'], g['sup'], g['src']
Z = int(sys.argv[1]); al, ah, cl, ch = -520, -220, -420, 180
for b0 in [int(v) for v in sys.argv[2:]]:
    im = np.asarray(FV[(cl - C0):(ch - C0), b0 - B0, (al - A0):(ah - A0)]).astype(np.float32)
    big = ndi.zoom(im, Z, order=1); big = np.clip((big - 30) * 255 / 170, 0, 255).astype(np.uint8)
    rgb = np.repeat(big[:, :, None], 3, 2); raw = rgb.copy()
    m = np.abs(b - b0) < 0.6
    for col, sel in [((255, 60, 60), m & (src == 1) & ~plate), ((60, 255, 60), m & (src == 2) & ~plate), ((60, 160, 255), m & (src == 0) & ~plate), ((255, 255, 0), m & plate & sup), ((255, 0, 255), m & plate & ~sup)]:
        xx = np.round((a[sel] - al) * Z).astype(int); yy = np.round((c[sel] - cl) * Z).astype(int); ok = (xx >= 0) & (xx < rgb.shape[1]) & (yy >= 0) & (yy < rgb.shape[0])
        for dx in (0, 1): rgb[yy[ok], np.minimum(xx[ok] + dx, rgb.shape[1] - 1)] = col
    Image.fromarray(np.concatenate([raw, np.zeros((raw.shape[0], 8, 3), np.uint8), rgb], 1)).save(V + 'bsec_b%+05d.png' % b0)
    print('saved', b0, raw.shape)
