"""p2d_zoomR.py al ah bl bh zoom c0 ... : zoomed c-sections, raw | X3 (red W5, green flank, magenta plate) + continuous air face R (cyan)."""
import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
from scipy import ndimage as ndi
D = '/dev/shm/pommeret_fable0358_plaque/'; V = '/dev/shm/pommeret_fable0358_plaque/view/'
FV = np.load(D + 'FV.npy', mmap_mode='r'); A0, A1, B0, B1, C0, C1 = np.load(D + 'FV_box.npy')
g = np.load(D + 'X3_abc.npz'); a, b, c, plate, sup, src = g['a'], g['b'], g['c'], g['plate'], g['sup'], g['src']
f = np.load(D + 'faces_a_tol1.5.npz'); rbl, rbh, rcl, rch, ral, rah = f['box']; R = np.load(D + 'peel_R.npy')
al, ah, bl, bh, Z = [int(v) for v in sys.argv[1:6]]
for c0 in [int(v) for v in sys.argv[6:]]:
    im = np.asarray(FV[c0 - C0])[::-1]
    crop = im[(B1 - bh):(B1 - bl), (al - A0):(ah - A0)].astype(np.float32)
    big = ndi.zoom(crop, Z, order=1); big = np.clip((big - 30) * 255 / 170, 0, 255).astype(np.uint8)
    rgb = np.repeat(big[:, :, None], 3, 2); raw = rgb.copy()
    def put(aa, bb, col, w=1):
        xx = np.round((aa - al) * Z).astype(int); yy = np.round((bh - bb) * Z).astype(int)
        for dx in range(w):
            for dy in range(w):
                ok = (xx + dx >= 0) & (xx + dx < rgb.shape[1]) & (yy + dy >= 0) & (yy + dy < rgb.shape[0]); rgb[yy[ok] + dy, xx[ok] + dx] = col
    m = np.abs(c - c0) < 0.6
    put(a[m & (src == 1) & ~plate & sup], b[m & (src == 1) & ~plate & sup], (255, 60, 60), 2); put(a[m & (src == 1) & ~plate & ~sup], b[m & (src == 1) & ~plate & ~sup], (150, 60, 60), 2)
    put(a[m & (src == 2) & ~plate], b[m & (src == 2) & ~plate], (60, 255, 60), 2); put(a[m & plate & sup], b[m & plate & sup], (255, 255, 0), 2); put(a[m & plate & ~sup], b[m & plate & ~sup], (255, 0, 255), 2)
    rr = R[c0 - rcl]; ok = np.isfinite(rr); put(rr[ok], np.arange(rbl, rbh)[ok].astype(np.float32), (0, 255, 255), 2)
    Image.fromarray(np.concatenate([raw, np.zeros((raw.shape[0], 8, 3), np.uint8), rgb], 1)).save(V + 'zR_c%+05d.png' % c0)
    print('saved', c0, raw.shape)
