"""ql2.py TAG [scale] : clean working view (no overlay): read order | inverted order, for a window."""
from lib import *
import cv2
tag = sys.argv[1]; sc = int(sys.argv[2]) if len(sys.argv) > 2 else 3
def tone(a): t = (255 * (1 - np.clip((np.nan_to_num(a, nan=0.2) - 0.2) / 0.5, 0, 1))).astype(np.uint8); r = np.stack([t, t, t], -1); r[~np.isfinite(a)] = (226, 214, 206); return r
a = np.load(f'{T0}/maps/{tag}_rv3_o+00_reverse.npz')['array'].astype(np.float32); b = np.load(f'{T0}/maps/{tag}_rv3_o+00_forward.npz')['array'].astype(np.float32)
g = np.load(f'{T0}/keep/{tag}_chart.npz'); win = g['win']; ra = tone(a); old = g['valid'] & (g['it'] == 0); ed = ndi.binary_dilation(old, iterations=4) & ~ndi.binary_dilation(old, iterations=1); ra[ed] = (0, 160, 0)
if os.path.exists(f'{T0}/keep/{tag}_cert.npz'): lk = np.load(f'{T0}/keep/{tag}_cert.npz')['linked'] & g['valid']; ed = ndi.binary_dilation(lk, iterations=5) & ~ndi.binary_dilation(lk, iterations=2) & ~old; ra[ed] = (230, 120, 0)
for row, yc in zip(range(-2, 8), [-950, -300, 350, 1000, 1602, 2275, 2931, 3581, 4231, 4881]):
    y = yc - win[0]
    if 0 <= y < ra.shape[0]: cv2.putText(ra, 'r%d' % row, (5, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (200, 0, 0), 4)
cv2.imwrite(f'{T0}/tmp/q2_{tag}_read.jpg', ra[::sc, ::sc], [cv2.IMWRITE_JPEG_QUALITY, 88]); cv2.imwrite(f'{T0}/tmp/q2_{tag}_inv.jpg', tone(b)[::sc, ::sc], [cv2.IMWRITE_JPEG_QUALITY, 88]); print(tag, ra[::sc, ::sc].shape, 'win', win)
