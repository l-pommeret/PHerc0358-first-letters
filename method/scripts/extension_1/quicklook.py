"""quicklook.py TAG [scale=3] : working view of maps/TAG_rv3_o+00_{reverse,forward,reverse_shuffle}.npz with the origin of each pixel (old chart / air / joint)."""
from lib import *
import cv2
tag = sys.argv[1]; sc = int(sys.argv[2]) if len(sys.argv) > 2 else 3
g = np.load(f'{T0}/keep/{tag}_chart.npz'); V = g['valid']; cls = g['cls']; win = g['win']
def tone(a): t = (255 * (1 - np.clip((np.nan_to_num(a, nan=0.2) - 0.2) / 0.5, 0, 1))).astype(np.uint8); r = np.stack([t, t, t], -1); r[~np.isfinite(a)] = (226, 214, 206); return r
outs = []
for nm in ['rv3_o+00_reverse', 'rv3_o+00_forward', 'rv3_o+00_reverse_shuffle']:
    fn = f'{T0}/maps/{tag}_{nm}.npz'
    if not os.path.exists(fn): continue
    a = np.load(fn)['array'].astype(np.float32); r = tone(a)
    if nm.endswith('reverse'):
        j = (cls == 2) & V; ed = j & ~ndi.binary_erosion(j, iterations=2); r[ed] = (60, 60, 230); o = (cls == 0) & V; ed = ndi.binary_dilation(o, iterations=3) & ~o; r[ed] = (0, 160, 0)
        for row, yc in zip(range(-2, 8), [-960, -320, 330, 960, 1620, 2270, 2930, 3580, 4230, 4880]):
            y = yc - win[0]
            if 0 <= y < r.shape[0]: cv2.putText(r, 'r%d' % row, (5, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (200, 0, 0), 4)
    outs.append(r[::sc, ::sc]); print(nm, 'frac>0.5 %.4f' % np.nanmean(a > 0.5), 'on new (cls>0) %.4f' % np.nanmean(a[(cls > 0) & V] > 0.5) if ((cls > 0) & V).any() else '')
for i, o in enumerate(outs): cv2.imwrite(f'{T0}/tmp/ql_{tag}_{i}.jpg', o, [cv2.IMWRITE_JPEG_QUALITY, 88])
print('written', len(outs), outs[0].shape)
