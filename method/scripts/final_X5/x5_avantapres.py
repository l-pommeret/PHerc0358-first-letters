"""x5_avantapres.py TAG NAME OUT.png [y0,y1,x0,x1] [zoom] : plate for the papyrologists: the same window of the previous mesh X3 (above; its holes in grey-blue) and of the
final mesh (below).  Reader V3 consensus, same tone.  Nothing is drawn in the pictures; labels and the 1 cm bar are in the margins."""
import sys, os, json, numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw, ImageFont
from xlib import *
TAG, NAME, out = sys.argv[1:4]; img = json.load(open(B + 'examen/%s.json' % NAME))
y0, y1, x0, x1 = map(int, sys.argv[4].split(',')) if len(sys.argv) > 4 else img['window_chart_px_y0_y1_x0_x1']; z = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
def body(cons, valid):
    t = (255 * (1 - np.clip((np.nan_to_num(cons, nan=.2) - .2) / .5, 0, 1))).astype(np.uint8); rgb = np.stack([t, t, t], -1); rgb[~valid] = (206, 214, 226); b = rgb[y0:y1, x0:x1]
    return cv2.resize(b, (int(b.shape[1] * z), int(b.shape[0] * z)), interpolation=cv2.INTER_LINEAR) if z != 1.0 else b
P, N, valid = geom(TAG); a = L(TAG + '_cons_rv3tta')[:valid.shape[0], :valid.shape[1]]; F2 = PO + 'fable0358_flanc2/'
v3 = np.load(F2 + 'keep/XG_meshchart.npz')['valid']; a3 = np.load(F2 + 'maps/XG_cons_rv3tta.npz')['array'].astype(np.float32)
b3 = body(a3, v3); b5 = body(a, valid); f = lambda s, b=False: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf' % ('-Bold' if b else ''), s)
ml, mt, gap, mb = 40, 150, 70, 150; im = Image.new('RGB', (ml + b5.shape[1] + 40, mt + b3.shape[0] + gap + b5.shape[0] + mb), (255, 255, 255)); d = ImageDraw.Draw(im)
im.paste(Image.fromarray(b3), (ml, mt)); im.paste(Image.fromarray(b5), (ml, mt + b3.shape[0] + gap))
d.text((30, 18), 'PHerc0358, site B — la même fenêtre avant (maillage X3) et après (maillage %s)' % NAME.split('_')[-1], fill=(0, 0, 0), font=f(30, True))
d.text((30, 62), 'Reader V3 gelé, moyenne de 4 passes ; ton linéaire de 0,20 (blanc) à 0,70 (noir) ; gris-bleu : pas de surface. Aucun trait dessiné, restauré ou complété ; aucune annotation dans les images.', fill=(40, 40, 40), font=f(21))
d.text((ml, mt - 34), 'AVANT — X3 (fable0358_flanc2) : plaque sous la barre de la rangée 2 et fond du pli de la rangée 4 hors du maillage', fill=(200, 95, 0), font=f(23, True))
d.text((ml, mt + b3.shape[0] + gap - 34), 'APRÈS — %s : la feuille suivie dans la plaque (face du flanc mesurée à l\'air) et au fond du pli de la rangée 4 (suivi de couche)' % NAME.split('_')[-1], fill=(200, 95, 0), font=f(23, True))
bar = int(round(img['bar_px'] * z)); xb = ml + 40; yb = mt + b3.shape[0] + gap + b5.shape[0] + 40; d.rectangle([xb, yb, xb + bar, yb + 10], fill=(0, 0, 0)); d.text((xb + bar + 18, yb - 16), '1 cm (mesuré en 3D sur le maillage)', fill=(0, 0, 0), font=f(28, True))
d.text((xb, yb + 50), 'Fenêtre de la carte : x %d–%d, y %d–%d ; 1 pixel = %.2f µm.' % (x0, x1, y0, y1, 9.362 / z), fill=(60, 60, 60), font=f(22))
im.save(out, optimize=True); print('wrote', out, im.size)
