"""crk.py STACK.npy OUT.npz [centre=12] : CT-only 'off-axis crackle' energy of a surface stack whose fibre weave is axis-aligned.
For each plane near the interface: fine-scale gradient (sigma 1 px); energy of the gradient that is NOT along the image axes,
E = 4 gx^2 gy^2 / (gx^2 + gy^2)  (= |g|^2 sin^2(2 theta): zero for horizontal/vertical fibre relief, maximal for obliques),
also the plain gradient energy |g|^2 and a line-top-hat version. No ink map, no learning."""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
st = np.load(sys.argv[1], mmap_mode='r'); out = sys.argv[2]; C = int(sys.argv[3]) if len(sys.argv) > 3 else 12
D, H, W = st.shape; valid = np.asarray(st[C]) > 0
res = {}
for dk in range(-4, 4):
    a = np.asarray(st[C + dk]).astype(np.float32)
    g = ndi.gaussian_filter(a, 1.0); gy = ndi.sobel(g, 0) / 8; gx = ndi.sobel(g, 1) / 8
    e = gx * gx + gy * gy; off = 4 * gx * gx * gy * gy / (e + 1.0)
    res[f'off{dk:+d}'] = off.astype(np.float16); res[f'all{dk:+d}'] = e.astype(np.float16)
    print('plane', dk, 'mean off', float(off[valid].mean()), 'mean all', float(e[valid].mean()), flush=True)
np.savez_compressed(out, valid=valid, **res)
