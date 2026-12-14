"""p2b_zoom.py al ah bl bh zoom c0 [c1 ...] : zoomed sections, raw | overlay side by side."""
import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
from scipy import ndimage as ndi
D = '/dev/shm/pommeret_fable0358_plaque/'; V = '/dev/shm/pommeret_fable0358_plaque/view/'
FV = np.load(D + 'FV.npy', mmap_mode='r'); A0, A1, B0, B1, C0, C1 = np.load(D + 'FV_box.npy')
g = np.load(D + 'X3_abc.npz'); a, b, c, plate, sup, src = g['a'], g['b'], g['c'], g['plate'], g['sup'], g['src']
al, ah, bl, bh, Z = [int(v) for v in sys.argv[1:6]]
for c0 in [int(v) for v in sys.argv[6:]]:
    im = np.asarray(FV[c0 - C0])[::-1]
    crop = im[(B1 - bh):(B1 - bl), (al - A0):(ah - A0)].astype(np.float32)
    big = ndi.zoom(crop, Z, order=1); big = np.clip((big - 30) * 255 / 170, 0, 255).astype(np.uint8)
    rgb = np.repeat(big[:, :, None], 3, 2); raw = rgb.copy()
    m = np.abs(c - c0) < 0.6
    for col, sel in [((255, 60, 60), m & (src == 1) & ~plate), ((60, 255, 60), m & (src == 2) & ~plate), ((60, 160, 255), m & (src == 0) & ~plate), ((255, 255, 0), m & plate & sup), ((255, 0, 255), m & plate & ~sup)]:
        xx = np.round((a[sel] - al) * Z).astype(int); yy = np.round((bh - b[sel]) * Z).astype(int); ok = (xx >= 0) & (xx < rgb.shape[1]) & (yy >= 0) & (yy < rgb.shape[0])
        rgb[yy[ok], xx[ok]] = col
    Image.fromarray(np.concatenate([raw, np.zeros((raw.shape[0], 8, 3), np.uint8), rgb], 1)).save(V + 'zoom_c%+05d.png' % c0)
    print('saved', c0, raw.shape)
