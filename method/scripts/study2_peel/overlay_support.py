import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
from scipy import ndimage as ndi
mp, geom, out = sys.argv[1:4]; ds = int(sys.argv[4]) if len(sys.argv) > 4 else 2
x = np.load(mp)['array'].astype(np.float32); g = np.load(geom); S = g['support']; V = g['valid']
t = (255 * (1 - np.clip((np.nan_to_num(x) - .2) / .5, 0, 1))).astype(np.uint8)
rgb = np.stack([t, t, t], -1)
Sc = ndi.binary_closing(S, iterations=3)
off = V & ~ndi.binary_dilation(Sc, iterations=6)
rgb[off] = (0.6 * rgb[off] + 0.4 * np.array([255, 170, 60])).astype(np.uint8)     # orange tint = extrapolated (no exposed interface)
rgb[~V] = 200
Image.fromarray(rgb[::ds, ::ds]).save(out)
ink = np.nan_to_num(x) > 0.5
print('ink px on closed support', float((ink & Sc).sum() / max(ink.sum(), 1)), 'ink px in extrapolated', float((ink & off).sum() / max(ink.sum(), 1)), 'closed support mm2', Sc.sum() * 9.362e-3 ** 2)
