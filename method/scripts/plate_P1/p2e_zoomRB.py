"""p2e_zoomRB.py al ah bl bh zoom c0 ... : c-sections, raw | W5 floor of X3 (red measured, dark red not) + flank state RB2 (green air, yellow joint, grey unmeasured)."""
import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
from scipy import ndimage as ndi
D = '/dev/shm/pommeret_fable0358_plaque/'; V = '/dev/shm/pommeret_fable0358_plaque/view/'
FV = np.load(D + 'FV.npy', mmap_mode='r'); A0, A1, B0, B1, C0, C1 = np.load(D + 'FV_box.npy')
g = np.load(D + 'X3_abc.npz'); a, b, c, plate, sup, src = g['a'], g['b'], g['c'], g['plate'], g['sup'], g['src']
s = np.load('/workdir/pommeret/ink0306/prix_out/fable0358_flanc/keep/RB2.npz'); rc0, rc1, rb0, rb1 = s['grid']; RA = s['A']; RS = s['S']; Rcls = s['cls']
al, ah, bl, bh, Z = [int(v) for v in sys.argv[1:6]]
for c0 in [int(v) for v in sys.argv[6:]]:
    im = np.asarray(FV[c0 - C0])[::-1]
    crop = im[(B1 - bh):(B1 - bl), (al - A0):(ah - A0)].astype(np.float32)
    big = ndi.zoom(crop, Z, order=1); big = np.clip((big - 30) * 255 / 170, 0, 255).astype(np.uint8)
    rgb = np.repeat(big[:, :, None], 3, 2); raw = rgb.copy()
    def put(aa, bb, col, w=2):
        xx = np.round((aa - al) * Z).astype(int); yy = np.round((bh - bb) * Z).astype(int)
        for dx in range(w):
            for dy in range(w):
                ok = (xx + dx >= 0) & (xx + dx < rgb.shape[1]) & (yy + dy >= 0) & (yy + dy < rgb.shape[0]); rgb[yy[ok] + dy, xx[ok] + dx] = col
    m = (np.abs(c - c0) < 0.6) & (src == 1)
    put(a[m & ~sup], b[m & ~sup], (130, 40, 40)); put(a[m & sup], b[m & sup], (255, 60, 60))
    ra = RA[c0 - rc0]; rs = RS[c0 - rc0]; rk = Rcls[c0 - rc0]; bb = np.arange(rb0, rb1).astype(np.float32); f = np.isfinite(ra)
    put(ra[f & ~rs], bb[f & ~rs], (150, 150, 150)); put(ra[f & rs & (rk == 2)], bb[f & rs & (rk == 2)], (255, 255, 0)); put(ra[f & rs & (rk == 1)], bb[f & rs & (rk == 1)], (60, 255, 60))
    Image.fromarray(np.concatenate([raw, np.zeros((raw.shape[0], 8, 3), np.uint8), rgb], 1)).save(V + 'zRB_c%+05d.png' % c0)
    print('saved', c0, raw.shape)
