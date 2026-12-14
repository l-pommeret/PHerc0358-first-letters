"""surfink.py PEEL.npz TAG face : sample the depth-sweep response volume on each peeled surface (linear interp along depth)."""
import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
from scipy import ndimage as ndi
M = '/workdir/pommeret/ink0306/prix_out/fable0358_2/maps/'; O = '/workdir/pommeret/ink0306/prix_out/fable0358_2/view/'; T = '/dev/shm/pommeret_fable0358_2/'
peel = np.load(sys.argv[1]); tag = sys.argv[2]; face = sys.argv[3]; offs = list(range(-40, 41, 4)); s = int(peel['stride']); C = int(peel['shape'][0]) // 2
R = np.stack([np.nan_to_num(np.load(f'{M}{tag}_rv3_o{o:+03d}_{face}.npz')['array'][::s, ::s].astype(np.float32)) for o in offs])
hs = peel['heights']; areas = peel['areas']; n = len(hs); print('surfaces', n, 'R', R.shape)
res = []
yy, xx = np.meshgrid(np.arange(R.shape[1]), np.arange(R.shape[2]), indexing='ij')
out = np.zeros((n,) + R.shape[1:], np.float16)
for i in range(n):
    h = hs[i].astype(np.float32); f = np.isfinite(h)
    o = (np.where(f, h, C) - C - offs[0]) / 4.0; o = np.clip(o, 0, len(offs) - 1.001); i0 = np.floor(o).astype(int); fr = o - i0
    v = R[i0, yy, xx] * (1 - fr) + R[i0 + 1, yy, xx] * fr; v[~f] = np.nan
    out[i] = v
    res.append((i + 1, int(areas[i]), float(np.nanmean(h)), float(np.nanmean(v[f] > 0.5)), float(np.nansum(v[f] > 0.5)) * s * s * 9.362e-3 ** 2))
np.save(T + f'surfink_{tag}_{face}.npy', out)
res.sort(key=lambda r: -r[4])
for r in res[:40]: print('surf %3d  area_px %7d  mean_k %5.1f  frac>0.5 %.3f  ink_mm2 %.2f' % r)
