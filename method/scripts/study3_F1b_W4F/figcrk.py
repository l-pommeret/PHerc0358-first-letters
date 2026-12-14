"""figcrk.py TEXMAP.npy OUT_PREFIX : evidence plates, one per mark: reader map | CT one voxel above the interface | same with the reader's
0.5 contour (thin yellow line) | cross-validated local-texture map (each pixel predicted by a network that never saw its band of rows)."""
import sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts')
from flib import *
T = '/dev/shm/pommeret_fable0358_3/'; st = np.load(T + 'F1b_stack.npy', mmap_mode='r'); rv = np.nan_to_num(np.load(sys.argv[3] if len(sys.argv) > 3 else T + 'F1_rv3cons.npy').astype(np.float32))
tex = np.load(sys.argv[1]).astype(np.float32); Sd = np.load(T + 'F1_Sd.npy'); out = sys.argv[2]
texs = nconv(tex * Sd, Sd, 3.0)
marks = {'N_rangee2': (1520, 1900, 800, 1380), 'Y_rangee2': (1560, 2020, 1880, 2320), 'IA_rangee3': (2170, 2620, 1760, 2400), 'arche_rangee2': (1500, 1820, 520, 860),
         'groupe_droit_rangee4': (2700, 3200, 1800, 2440), 'signe_rangee1': (960, 1380, 1880, 2430), 'barre_rangee1': (1060, 1400, 1480, 1900), 'point_exclamation_rangee3': (2180, 2620, 760, 1080),
         'milieu_rangee3': (2150, 2650, 1080, 1800), 'trait_court_rangee2': (1500, 1900, 1440, 1880), 'gauche_rangee4': (2760, 3260, 560, 1200)}
for nm, (y0, y1, x0, x1) in marks.items():
    sc = 1.5; rs = lambda a, i=cv2.INTER_LANCZOS4: cv2.resize(a, None, fx=sc, fy=sc, interpolation=i)
    r = cv2.cvtColor(rs(255 - n8(rv[y0:y1, x0:x1], .2, .7)), cv2.COLOR_GRAY2BGR)
    c = rs(n8(np.asarray(st[11, y0:y1, x0:x1]), 50, 175)); c1 = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR); c2 = c1.copy()
    m = rs(rv[y0:y1, x0:x1], cv2.INTER_LINEAR); cs, _ = cv2.findContours((m > .5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(c2, cs, -1, (0, 220, 255), 1)
    t = 255 - n8(texs[y0:y1, x0:x1], .15, .85); t[~Sd[y0:y1, x0:x1]] = 215; t = cv2.cvtColor(rs(t, cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR)
    sep = np.full((r.shape[0], 6, 3), 255, np.uint8); body = np.concatenate([r, sep, c1, sep, c2, sep, t], 1)
    bar = int(round(1000 / 9.362 * sc)); foot = np.full((34, body.shape[1], 3), 255, np.uint8); cv2.rectangle(foot, (8, 12), (8 + bar, 17), (0, 0, 0), -1); cv2.putText(foot, '1 mm', (16 + bar, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(f'{out}{nm}.png', np.concatenate([body, foot], 0))
print('done')
