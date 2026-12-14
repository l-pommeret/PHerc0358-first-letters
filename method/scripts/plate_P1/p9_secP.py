"""p9_secP.py TAG al ah bl bh zoom c0 ... : c-sections with the snapped surface of TAG overlaid (green: interface measured with air gap >= 3,
orange: measured, gap < 3, magenta: not measured) ; raw | overlay."""
import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
from scipy import ndimage as ndi
T = sys.argv[1]; D = '/dev/shm/pommeret_fable0358_plaque/'; V = '/dev/shm/pommeret_fable0358_plaque/view/'; PO = '/workdir/pommeret/ink0306/prix_out/'
FV = np.load(D + 'FV.npy', mmap_mode='r'); A0, A1, B0, B1, C0, C1 = np.load(D + 'FV_box.npy')
f = np.load(PO + 'fable0358_avantbeta/keep/FV_frame.npz'); o, tr, tc, n = f['o'], f['tr'], f['tc'], f['n']
g = np.load(D + '%s_geom.npz' % T); Q = g['Q']; val = g['valid']; sup = g['support']; gap = np.load(D + '%s_aux.npz' % T)['gap']
ys, xs = np.nonzero(val); q = Q[:, ys, xs].T - o; a = q @ tr; b = q @ n; c = q @ tc; sp = sup[ys, xs]; gp = gap[ys, xs]
al, ah, bl, bh, Z = [int(v) for v in sys.argv[2:7]]
for c0 in [int(v) for v in sys.argv[7:]]:
    im = np.asarray(FV[c0 - C0])[::-1]; crop = im[(B1 - bh):(B1 - bl), (al - A0):(ah - A0)].astype(np.float32)
    big = ndi.zoom(crop, Z, order=1); big = np.clip((big - 30) * 255 / 170, 0, 255).astype(np.uint8); rgb = np.repeat(big[:, :, None], 3, 2); raw = rgb.copy()
    m = np.abs(c - c0) < 0.6
    for col, sel in [((255, 0, 255), m & ~sp), ((255, 160, 0), m & sp & (gp < 3)), ((60, 255, 60), m & sp & (gp >= 3))]:
        xx = np.round((a[sel] - al) * Z).astype(int); yy = np.round((bh - b[sel]) * Z).astype(int)
        for dx in (0, 1):
            ok = (xx + dx >= 0) & (xx + dx < rgb.shape[1]) & (yy >= 0) & (yy < rgb.shape[0]); rgb[yy[ok], xx[ok] + dx] = col
    Image.fromarray(np.concatenate([raw, np.zeros((raw.shape[0], 8, 3), np.uint8), rgb], 1)).save(V + 'sec%s_c%+05d.png' % (T, c0)); print('saved', c0)
