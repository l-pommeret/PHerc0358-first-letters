"""plate_box.py NAME y0,y1,x0,x1 TITLE [zoom] : plate of one chart box of the global canvas, full resolution, nothing drawn on the data. Panels: Reader V3 (mean of 4 passes)
on the supported surface ; the same, faces in the air only ; inverted plane order ; permuted planes ; tube384 if available ; CT 1-2 voxels under the face ; origin of every pixel."""
import sys, os; sys.dont_write_bytecode = True
from lib import *
from PIL import Image, ImageDraw, ImageFont
name = sys.argv[1]; y0, y1, x0, x1 = [int(v) for v in sys.argv[2].split(',')]; title = sys.argv[3]
def font(s, bold=False): return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf' % ('-Bold' if bold else ''), s)
def tone(a, lo=.2, hi=.7): t = (255 * (1 - np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0, 1))).astype(np.uint8); r = np.stack([t, t, t], -1); r[~np.isfinite(a)] = (206, 214, 226); return r
g = np.load(f'{T0}/keep/Gx_geo.npz'); Y0, X0 = int(g['win'][0]), int(g['win'][2]); sl = (slice(y0 - Y0, y1 - Y0), slice(x0 - X0, x1 - X0)); st = g['status'][sl]; ex = g['expo'][sl]; ct = g['ct'][sl].astype(np.float32); V = g['valid'][sl]
L = lambda s: np.load(f'{T0}/keep/Gx_{s}.npz')['array'].astype(np.float32)[sl] if os.path.exists(f'{T0}/keep/Gx_{s}.npz') else None
sup = np.isin(st, (1, 2, 3, 5)); cons = L('cons_rv3tta'); a1 = np.where(sup, cons, np.nan); a2 = np.where(sup & np.isin(ex, (2, 3)) & np.isin(st, (1, 2, 5)), cons, np.nan); p2 = tone(a2); p2[sup & ~np.isfinite(a2)] = (232, 226, 206)
panels = [(tone(a1), '1. Reader V3 gelé, moyenne de 4 passes, ton linéaire 0,20 (blanc) – 0,70 (noir). Surface X5b + parties soutenues. Gris-bleu : pas de surface soutenue.'), (p2, '2. Le même, limité aux faces mesurées à l’air (beige : face sous contact ou portée, non montrée).'),
          (tone(np.where(sup, L('rv3_o+00_forward'), np.nan)), '3. Témoin : Reader V3, ordre des plans inversé.'), (tone(np.where(sup, L('rv3_o+00_reverse_shuffle'), np.nan)), '4. Témoin : Reader V3, plans mélangés.')]
tb = L('tube_o+00_reverse')
if tb is not None and np.isfinite(tb[sup]).mean() > 0.5: panels.append((tone(np.where(sup, tb, np.nan)), '5. Autre lecteur gelé : tube384, ordre lu.'))
lo_, hi_ = np.percentile(ct[V][::5], [1, 99.5]); p = np.stack([np.clip((ct - lo_) / max(hi_ - lo_, 1), 0, 1) * 255] * 3, -1).astype(np.uint8); p[~V] = (206, 214, 226); panels.append((p, '%d. CT 1–2 voxels sous la face (fibres du papyrus), toute la surface suivie.' % (len(panels) + 1)))
p4 = np.full(st.shape + (3,), (206, 214, 226), np.uint8); air = (ex == 2) | (ex == 3)
for codes, ca, cc in (((1,), (238, 238, 238), (196, 196, 196)), ((2, 5), (40, 150, 60), (40, 150, 60)), ((3,), (165, 215, 165), (165, 215, 165)), ((6,), (60, 115, 205), (60, 115, 205)), ((4,), (236, 222, 190), (236, 222, 190))):
    m_ = np.isin(st, codes); p4[m_ & air] = ca; p4[m_ & ~air] = cc
panels.append((p4, '%d. Origine : gris = X5b ; vert = face mesurée soutenue ; vert pâle = portée (contact) dans la partie soutenue ; bleu = face mesurée non soutenue ; beige = portée ailleurs.' % (len(panels) + 1)))
hh, ww = st.shape; pad = 46; top = 110; im = Image.new('RGB', (max(ww + 60, 1900), top + len(panels) * (hh + pad) + 90), (255, 255, 255)); d = ImageDraw.Draw(im)
d.text((30, 14), 'PHerc0358, site B, feuille F1 — %s. y %d à %d, x %d à %d (repère de X5b). 1 px = 1 voxel = 9,362 µm. Rien n’est dessiné sur les données.' % (title, y0, y1, x0, x1), fill=(0, 0, 0), font=font(22, True))
for i, (p, t) in enumerate(panels):
    y = top + i * (hh + pad); d.text((30, y - 30), t, fill=(30, 30, 30), font=font(19)); im.paste(Image.fromarray(p), (30, y))
yb = top + len(panels) * (hh + pad) + 10; d.rectangle([30, yb, 30 + 1068, yb + 8], fill=(0, 0, 0)); d.text((30 + 1068 + 14, yb - 12), '1 cm (nominal : 1068 px)', fill=(0, 0, 0), font=font(24, True))
fn = f'{T0}/planches/PHerc0358_F1_geom_{name}_sans_annotation.jpg'; im.save(fn, quality=90); print('plate', fn, im.size)
