"""sec2.py OUT.png y_row xf s0,s1 t0,t1 [coff=0] : native CT section in the plane (row direction d, sheet normal n) of F1 at chart point (y_row, xf),
shifted by coff voxels along the column direction c = d x n. Image columns = s (towards the LEFT of the F1 image), rows = t (air side of F1 up)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flib import *
from scipy import ndimage as ndi
from ct import load
T = '/dev/shm/pommeret_fable0358_3/'; Q = np.load(T + 'F1_Q.npy', mmap_mode='r'); g = np.load(T + 'F1b_geom.npz'); N = g['N'].astype(np.float32); S = g['support']
out = sys.argv[1]; yy = int(sys.argv[2]); xf = int(sys.argv[3]); s0, s1 = map(int, sys.argv[4].split(',')); t0, t1 = map(int, sys.argv[5].split(',')); coff = float(sys.argv[6]) if len(sys.argv) > 6 else 0.
def frame(yy, xf):
    p0 = np.asarray(Q[:, yy, xf]); d = np.asarray(Q[:, yy, xf - 300]) - np.asarray(Q[:, yy, xf + 300]); d /= np.linalg.norm(d)
    n = N[:, yy - 20:yy + 20, xf - 20:xf + 20].reshape(3, -1).mean(1); n -= d * (n @ d); n /= np.linalg.norm(n); c = np.cross(d, n); return p0, d, n, c
p0, d, n, c = frame(yy, xf); p0 = p0 + coff * c
s = np.arange(s0, s1, dtype=np.float32); t = np.arange(t0, t1, dtype=np.float32)
pts = p0[:, None, None] + d[:, None, None] * s[None, None, :] + n[:, None, None] * (-t)[None, :, None]
lo = np.maximum(np.floor(pts.min((1, 2)) - 2).astype(int), 0); hi = np.ceil(pts.max((1, 2)) + 3).astype(int)
print('frame p0', p0.round(0), 'd', d.round(3), 'n', n.round(3), 'c', c.round(3), 'box GiB', np.prod(hi - lo) / 2**30, flush=True)
# load slab by slab along the thinnest box axis is not needed: sample in tiles to limit memory
img = np.zeros((len(t), len(s)), np.uint8); B = 400
for i0 in range(0, len(t), B):
    for j0 in range(0, len(s), B):
        pp = pts[:, i0:i0 + B, j0:j0 + B]; l = np.maximum(np.floor(pp.min((1, 2)) - 2).astype(int), 0); h = np.ceil(pp.max((1, 2)) + 3).astype(int)
        blk = load(l, h, quiet=True); img[i0:i0 + B, j0:j0 + B] = ndi.map_coordinates(blk, pp - l[:, None, None], order=1, mode='constant', cval=0, prefilter=False)
np.save(out.replace('.png', '.npy'), img); np.savez(out.replace('.png', '_frame.npz'), p0=p0, d=d, n=n, c=c, s0=s0, t0=t0)
im = cv2.cvtColor(n8(img, 40, 200), cv2.COLOR_GRAY2BGR)
xs = np.arange(0, Q.shape[2], 2); qq = np.asarray(Q[:, yy, :])[:, xs]; rel = qq - p0[:, None]; ss = d @ rel; tt = -(n @ rel); off = c @ rel
for a, b, o, v in zip(ss, tt, off, S[yy, xs]):
    if s0 <= a < s1 - 1 and t0 <= b < t1 - 1 and abs(o) < 25: cv2.circle(im, (int(round(a - s0)), int(round(b - t0))), 2, (0, 255, 0) if v else (0, 160, 255), -1)
cv2.imwrite(out, im); from ct import STATS; print('done', img.shape, STATS)
