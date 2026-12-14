import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
M = '/workdir/pommeret/ink0306/prix_out/fable0358_2/maps/'; T = '/dev/shm/pommeret_fable0358_2/'; O = '/workdir/pommeret/ink0306/prix_out/fable0358_2/view/'
tag = sys.argv[1]; boxes = [tuple(map(int, b.split(','))) for b in sys.argv[3:]]; out = sys.argv[2]
rv3 = np.nan_to_num(np.load(f'{M}{tag}_rv3_o+00_reverse.npz')['array'].astype(np.float32))
others = [np.nan_to_num(np.load(f'{M}{tag}_{m}_o+00_reverse.npz')['array'].astype(np.float32)) for m in ('tube', 'u3d', 'trace')]
cons = (rv3 + sum(others)) / 4
st = np.load(T + f'{tag}_stack.npy', mmap_mode='r')
def tone(a, lo=.2, hi=.7): return (255 * (1 - np.clip((a - lo) / (hi - lo), 0, 1))).astype(np.uint8)
rows = []
for (y0, y1, x0, x1) in boxes:
    ct = [np.clip((np.asarray(st[k, y0:y1, x0:x1]).astype(np.float32) - 50) / 120, 0, 1) * 255 for k in (11, 12, 13)]
    tiles = [tone(rv3[y0:y1, x0:x1]), tone(cons[y0:y1, x0:x1], .15, .6)] + [c.astype(np.uint8) for c in ct]
    tiles = [np.pad(t, ((0, 4), (0, 4)), constant_values=255) for t in tiles]
    rows.append(np.hstack(tiles))
W = max(r.shape[1] for r in rows); rows = [np.pad(r, ((0, 0), (0, W - r.shape[1])), constant_values=255) for r in rows]
Image.fromarray(np.vstack(rows)).save(out); print(np.vstack(rows).shape)
