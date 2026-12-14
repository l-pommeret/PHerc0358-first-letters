"""foldsec.py OUT_PREFIX y_row[,y_row...] [x_from=900] [reach=1500] [half=420] : native CT sections in the plane (row direction, sheet normal) of F1,
through a text row, continued far beyond the left edge of the chart, to see where the sheet goes at the fold. Row direction and normal are taken
from the F1 position field at the given abscissa and kept fixed (a planar cut)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flib import *
from scipy import ndimage as ndi
from ct import load
T = '/dev/shm/pommeret_fable0358_3/'; Q = np.load(T + 'F1_Q.npy', mmap_mode='r'); g = np.load(T + 'F1b_geom.npz'); N = g['N'].astype(np.float32)
out = sys.argv[1]; ys = list(map(int, sys.argv[2].split(','))); xf = int(sys.argv[3]) if len(sys.argv) > 3 else 900; reach = int(sys.argv[4]) if len(sys.argv) > 4 else 1500; half = int(sys.argv[5]) if len(sys.argv) > 5 else 420
for yy in ys:
    p0 = np.asarray(Q[:, yy, xf]); pa = np.asarray(Q[:, yy, xf + 300]); pb = np.asarray(Q[:, yy, xf - 300]); d = (pb - pa); d /= np.linalg.norm(d)      # towards the LEFT of the image
    n = N[:, yy - 20:yy + 20, xf - 20:xf + 20].reshape(3, -1).mean(1); n -= d * (n @ d); n /= np.linalg.norm(n)                                   # towards the air side
    s = np.arange(-300, reach, dtype=np.float32); t = np.arange(-half, half + 1, dtype=np.float32)
    pts = p0[:, None, None] + d[:, None, None] * s[None, None, :] + n[:, None, None] * (-t)[None, :, None]     # rows: air side on top
    lo = np.floor(pts.min((1, 2)) - 2).astype(int); hi = np.ceil(pts.max((1, 2)) + 3).astype(int); lo = np.maximum(lo, 0)
    print('row', yy, 'p0 zyx', p0.round(0), 'dir(left) zyx', d.round(3), 'normal zyx', n.round(3), 'box', lo, hi, 'GiB', np.prod(hi - lo) / 2**30, flush=True)
    blk = load(lo, hi, quiet=True); img = ndi.map_coordinates(blk, pts - lo[:, None, None], order=1, mode='constant', cval=0, prefilter=False)
    im = cv2.cvtColor(n8(img, 40, 200), cv2.COLOR_GRAY2BGR)
    # mark the F1 chart positions along this row (projected): where the chart says the surface is
    xs = np.arange(0, 3313, 4); qq = np.asarray(Q[:, yy, :])[:, xs]; rel = qq - p0[:, None]; ss = d @ rel; tt = -(n @ rel); vv = g['support'][yy, xs]
    for a, b, v in zip(ss, tt, vv):
        if -300 <= a < reach and abs(b) <= half and v: im[int(round(b)) + half, int(round(a)) + 300] = (0, 200, 0)
    cv2.line(im, (300, 0), (300, 14), (0, 0, 255), 2)
    cv2.putText(im, f'coupe native, rangee y={yy} ; origine (trait rouge) = x {xf} px de F1 ; vers la GAUCHE de l image F1 -> ; air de F1 en haut ; points verts = face F1 mesuree', (10, im.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(f'{out}_y{yy}.png', im); np.save(f'{out}_y{yy}.npy', img.astype(np.uint8))
from ct import STATS; print(STATS)
