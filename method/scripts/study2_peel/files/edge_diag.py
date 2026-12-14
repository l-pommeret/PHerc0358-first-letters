import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
from PIL import Image
K = '/workdir/pommeret/ink0306/prix_out/fable0358_2/keep/'
g = np.load(K + 'L1_geom.npz'); S = g['support']; hs = g['hs']; tg = np.load(K + 'BL_thick_geom.npz'); V = tg['valid']
Sc = ndi.binary_closing(S, iterations=4); Sc = ndi.binary_fill_holes(Sc)
edge = Sc & ~ndi.binary_erosion(Sc, iterations=3)
dV = ndi.distance_transform_edt(V)
he = hs[edge] - 48
print('edge px', int(edge.sum()), 'near chart boundary (<40px)', float((dV[edge] < 40).mean()), 'slab exit |h|>38', float((np.abs(he) > 38).mean()), 'h quantiles on edge', np.percentile(he, [1, 10, 50, 90, 99]))
print('h over support quantiles', np.percentile(hs[S] - 48, [1, 5, 25, 50, 75, 95, 99]))
# picture: height colour on support, chart valid in grey
rgb = np.full(S.shape + (3,), 255, np.uint8); rgb[V] = 215
h = np.clip((hs - 48) / 45, -1, 1)
col = np.stack([np.clip(1 + h, 0, 1), 1 - np.abs(h), np.clip(1 - h, 0, 1)], -1)   # blue = above (negative), red = below
rgb[Sc] = (col[Sc] * 255).astype(np.uint8)
Image.fromarray(rgb[::4, ::4]).save('/workdir/pommeret/ink0306/prix_out/fable0358_2/view/L1_height.png')
