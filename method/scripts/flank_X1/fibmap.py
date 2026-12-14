"""fibmap.py STACK.npy OUT.npz [plane=13] [block=160] : local orientation of the fibre weave (modulo 90 deg) on the interface plane of a flattened stack.
Order-4 moment of the gradient orientation in blocks ; angle in (-45, 45] deg (0 = weave parallel to the image axes), coherence in [0, 1]. No ink input."""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
st = np.load(sys.argv[1], mmap_mode='r'); out = sys.argv[2]; k = int(sys.argv[3]) if len(sys.argv) > 3 else 13; B = int(sys.argv[4]) if len(sys.argv) > 4 else 160
img = np.asarray(st[k]).astype(np.float32); mask = ndi.binary_erosion(img > 0, iterations=6)
g = ndi.gaussian_filter(img, 2.0); gy = ndi.sobel(g, 0); gx = ndi.sobel(g, 1); w = np.hypot(gx, gy); w = np.minimum(w, np.percentile(w[mask], 99)) * mask; th = np.arctan2(gy, gx)
re = ndi.uniform_filter(w * np.cos(4 * th), B); im = ndi.uniform_filter(w * np.sin(4 * th), B); ww = ndi.uniform_filter(w, B); cov = ndi.uniform_filter(mask.astype(np.float32), B)
s = B // 4; re, im, ww, cov = re[::s, ::s], im[::s, ::s], ww[::s, ::s], cov[::s, ::s]
ang = np.degrees(np.arctan2(im, re)) / 4; coh = np.hypot(re, im) / np.maximum(ww, 1e-6); ok = cov > 0.6
np.savez_compressed(out, angle=np.where(ok, ang, np.nan).astype(np.float32), coherence=np.where(ok, coh, np.nan).astype(np.float32), step=s, block=B)
print('fibre map', ang.shape, 'median angle %.2f deg, coherence median %.3f' % (np.nanmedian(ang[ok]), np.nanmedian(coh[ok])))
