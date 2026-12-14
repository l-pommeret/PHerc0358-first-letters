"""x_planche.py TAG NAME OUT.png [y0,y1,x0,x1] [zoom] : clear plate for the papyrologists: the Reader V3 consensus of a window of the final joined mesh, in grey,
WITHOUT any annotation inside the picture (no outline, no bracket, no number, nothing drawn, restored or completed). Row labels and the 1 cm bar are in the margins.
Default window: the one of the examination image."""
import sys, os, json, numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw, ImageFont
from xlib import *
TAG, NAME, out = sys.argv[1:4]; img = json.load(open(B + 'examen/%s.json' % NAME))
y0, y1, x0, x1 = map(int, sys.argv[4].split(',')) if len(sys.argv) > 4 else img['window_chart_px_y0_y1_x0_x1']; z = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
P, N, valid = geom(TAG); a = L(TAG + '_cons_rv3tta')[:valid.shape[0], :valid.shape[1]]
t = (255 * (1 - np.clip((np.nan_to_num(a, nan=.2) - .2) / .5, 0, 1))).astype(np.uint8); rgb = np.stack([t, t, t], -1); rgb[~valid] = (206, 214, 226); body = rgb[y0:y1, x0:x1]
if z != 1.0: body = cv2.resize(body, (int(body.shape[1] * z), int(body.shape[0] * z)), interpolation=cv2.INTER_LINEAR)
f = lambda s, b=False: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf' % ('-Bold' if b else ''), s)
ml, mt, mb = 190, 120, 150; im = Image.new('RGB', (ml + body.shape[1] + 40, mt + body.shape[0] + mb), (255, 255, 255)); d = ImageDraw.Draw(im); im.paste(Image.fromarray(body), (ml, mt))
d.text((30, 20), 'PHerc0358, site B — surface réunie sans trou (face de W5 + flanc du pli, plaque sous la barre et fond du pli de la rangée 4 greffés), maillage %s' % NAME, fill=(0, 0, 0), font=f(30, True))
d.text((30, 64), 'Reader V3 gelé, moyenne de 4 passes ; ton linéaire de 0,20 (blanc) à 0,70 (noir) ; gris-bleu : pas de surface. Aucun trait dessiné, restauré ou complété ; aucune annotation dans l\'image.', fill=(40, 40, 40), font=f(22))
for r, v in img['rows'].items():
    a_, b_ = v['rect_chart_px_y0_y1_x0_x1'][:2]; yc = (a_ + b_) / 2
    if y0 <= yc < y1: Y = mt + (yc - y0) * z; d.text((24, Y - 18), 'rangée %s' % r, fill=(200, 95, 0), font=f(28, True)); d.line([ml - 22, Y, ml - 6, Y], fill=(200, 95, 0), width=3)
bar = int(round(img['bar_px'] * z)); xb = ml + 40; yb = mt + body.shape[0] + 40; d.rectangle([xb, yb, xb + bar, yb + 10], fill=(0, 0, 0)); d.text((xb + bar + 18, yb - 16), '1 cm (mesuré en 3D sur le maillage)', fill=(0, 0, 0), font=f(28, True))
d.text((xb, yb + 50), 'Fenêtre de la carte : x %d–%d, y %d–%d ; 1 pixel = %.2f µm.' % (x0, x1, y0, y1, 9.362 / z), fill=(60, 60, 60), font=f(22))
im.save(out, optimize=True); print('wrote', out, im.size)
