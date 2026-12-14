"""p2_sections.py c0 [c1 ...] : CT sections of the fold frame at constant c (horizontal = a, vertical = b, air side up), X3 overlaid."""
import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
D = '/dev/shm/pommeret_fable0358_plaque/'; V = '/dev/shm/pommeret_fable0358_plaque/view/'
FV = np.load(D + 'FV.npy', mmap_mode='r'); A0, A1, B0, B1, C0, C1 = np.load(D + 'FV_box.npy')
g = np.load(D + 'X3_abc.npz'); a, b, c, plate, sup, src = g['a'], g['b'], g['c'], g['plate'], g['sup'], g['src']
ov = '--raw' not in sys.argv
for c0 in [int(v) for v in sys.argv[1:] if not v.startswith('--')]:
    im = np.asarray(FV[c0 - C0])[::-1]  # b up
    al, ah, bl, bh = -900, 100, -200, 500
    crop = im[(B1 - bh):(B1 - bl), (al - A0):(ah - A0)]
    rgb = np.repeat(crop[:, :, None], 3, 2).astype(np.uint8)
    rgb = np.kron(rgb, np.ones((2, 2, 1), np.uint8))
    if ov:
        m = np.abs(c - c0) < 0.6
        for col, sel in [((255, 60, 60), m & (src == 1) & ~plate), ((60, 255, 60), m & (src == 2) & ~plate), ((60, 160, 255), m & (src == 0) & ~plate), ((255, 255, 0), m & plate & sup), ((255, 0, 255), m & plate & ~sup)]:
            xx = np.round((a[sel] - al) * 2).astype(int); yy = np.round((bh - b[sel]) * 2).astype(int); ok = (xx >= 0) & (xx < rgb.shape[1]) & (yy >= 0) & (yy < rgb.shape[0])
            rgb[yy[ok], xx[ok]] = col
    Image.fromarray(rgb).save(V + 'sec_c%+05d%s.png' % (c0, '' if ov else '_raw'))
    print('saved', c0)
