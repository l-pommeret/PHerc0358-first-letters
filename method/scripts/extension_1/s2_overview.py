"""s2_overview.py : overview sections (level 2) in the planes of the native sections, with the X5b mesh overlaid."""
from lib import *
import cv2
V = np.load(f'{T0}/L2box.npy', mmap_mode='r'); lo = np.load(f'{T0}/L2box_lo.npy'); P = load_tifxyz(X5B)
for n in sys.argv[1:]:
    s = np.load(f'{T0}/tmp/sec_{n}.npz'); O, u, v = s['O'], s['u'], s['v']; nu, nv = int(s['nu']), int(s['nv'])
    C = O + u * nu / 2 + v * nv / 2; R = 2300; st = 4
    O2 = C - u * R - v * R; n2 = 2 * R // st
    aa, bb = np.meshgrid(np.arange(n2, dtype=np.float32), np.arange(n2, dtype=np.float32), indexing='ij')
    pts = O2[:, None] + u[:, None] * (bb.ravel() * st) + v[:, None] * (aa.ravel() * st)
    img = ndi.map_coordinates(V, pts / 4 - lo[:, None], order=1, mode='constant', cval=0, output=np.float32).reshape(n2, n2)
    a, b, ii, jj = project_mesh(P, O2, u, v, step=st, thick=3.0)
    rgb = cv2.cvtColor(np.clip(img * 1.3, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for A, B in zip(a, b):
        if 0 <= A < n2 - 1 and 0 <= B < n2 - 1: rgb[int(A):int(A) + 2, int(B):int(B) + 2] = (0, 255, 255)
    cv2.imwrite(f'{T0}/tmp/ov_{n}.jpg', rgb, [cv2.IMWRITE_JPEG_QUALITY, 88]); print(n, rgb.shape)
