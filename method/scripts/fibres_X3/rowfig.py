"""rowfig.py NAME y0,y1,x0,x1 OUT.png [zoom=1] [title] : panel of one window of the joined surface: Reader V3 consensus, the three other readers, their geometric mean,
the two procedure controls (forward order, shuffled planes), raw CT at the interface, and a map of where the interface is measured / which patch.
Nothing is drawn on the maps (labels are in the margins)."""
import sys, os, numpy as np, cv2
sys.dont_write_bytecode = True
from PIL import Image, ImageDraw, ImageFont
N = sys.argv[1]; y0, y1, x0, x1 = map(int, sys.argv[2].split(',')); out = sys.argv[3]; z = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; title = sys.argv[5] if len(sys.argv) > 5 else ''
M = 'maps/%s_' % N; L = lambda t: np.load(M + t + '.npz')['array'].astype(np.float32)[y0:y1, x0:x1]
def tone(a, lo=.2, hi=.7): t = (255 * (1 - np.clip((np.nan_to_num(a) - lo) / (hi - lo), 0, 1))).astype(np.uint8); t[~np.isfinite(a)] = 215; return t
panels = []
for lab, t, lo, hi in [('Reader V3, moyenne de 4 passes', 'cons_rv3tta', .2, .7), ('tube384', 'tube_o+00_reverse', .2, .7), ('u3d256', 'u3d_o+00_reverse', .2, .7), ('TRACE', 'trace_o+00_reverse', .2, .7),
                       ('moyenne géométrique des 4 lecteurs', 'geo4', .15, .6), ('TÉMOIN : Reader V3, ordre des plans inversé', 'rv3_o+00_forward', .2, .7), ('TÉMOIN : Reader V3, plans permutés', 'rv3_o+00_reverse_shuffle', .2, .7)]:
    if os.path.exists(M + t + '.npz'): panels.append((lab, tone(L(t), lo, hi)))
st = np.load('keep/%s_stack.npy' % N, mmap_mode='r'); ct = np.asarray(st[12][y0:y1, x0:x1]).astype(np.float32); panels.append(('CT brut au plan de l\'interface (aucun modèle)', np.where(ct > 0, np.clip((ct - 60) * 1.6, 0, 255), 215).astype(np.uint8)))
SN = os.environ.get('SNAP', N); g = np.load('keep/%s_geom.npz' % SN); S = g['support'][y0:y1, x0:x1]; lb = np.load('keep/%s_labels.npz' % SN); src = lb['src'][y0:y1, x0:x1]
V = (np.load('keep/%s_meshchart.npz' % N)['valid'] if os.path.exists('keep/%s_meshchart.npz' % N) else g['valid'])[y0:y1, x0:x1]; S = S[:V.shape[0], :V.shape[1]] & V; src = src[:V.shape[0], :V.shape[1]]
sm = np.full(S.shape + (3,), 215, np.uint8); base = {1: (150, 150, 150), 2: (110, 170, 110), 3: (230, 180, 60), 0: (150, 150, 150)}
for k, c in base.items(): sm[V & (src == k)] = c
sm[V & S] = (sm[V & S] * 0.25 + 255 * 0.75).astype(np.uint8)
f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20); H, W = int((y1 - y0) * z), int((x1 - x0) * z); pad = 34
ims = [Image.fromarray(cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR)).convert('RGB') for _, p in panels] + [Image.fromarray(cv2.resize(sm, (W, H), interpolation=cv2.INTER_NEAREST))]
labs = [l for l, _ in panels] + ['interface mesurée (clair) ou interpolée (foncé) ; gris = W5, vert = flanc, jaune = bande de charnière']
ncol = 2 if W < 1500 else 1; nrow = (len(ims) + ncol - 1) // ncol; can = Image.new('RGB', (ncol * (W + 12) + 12, 60 + nrow * (H + pad)), (255, 255, 255)); d = ImageDraw.Draw(can)
d.text((12, 8), title + '   [fenêtre x %d–%d, y %d–%d ; 1 px = %.1f µm]' % (x0, x1, y0, y1, 9.362 / z), fill=(0, 0, 0), font=f)
for i, (im, lab) in enumerate(zip(ims, labs)):
    r, c = divmod(i, ncol); X = 12 + c * (W + 12); Y = 60 + r * (H + pad); can.paste(im, (X, Y + 26)); d.text((X, Y), lab, fill=(0, 0, 0), font=f)
bar = int(round(1000 / 9.362 * z)); d.rectangle([can.size[0] - bar - 20, 34, can.size[0] - 20, 40], fill=(0, 0, 0)); d.text((can.size[0] - bar - 90, 26), '1 mm', fill=(0, 0, 0), font=f)
can.save(out); print('wrote', out, can.size)
