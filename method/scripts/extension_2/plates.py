"""plates.py OUTDIR : one plate per row position (measured rows 1-4, expected rows elsewhere), full resolution (1 px = 1 voxel), nothing drawn on the data.
Each plate stacks, for the band of the row (+-3.2 mm) over the whole width of the followed surface:
  1. Reader V3 (mean of 4 passes where available, else single pass), surface linked to X5b without tear (certified part) ;
  2. the same with only the pixels whose face is in the air (open or thin air) : under contact the reader is not valid ;
  3. CT 1-2 voxels under the face (fibres) ;
  4. origin and exposure of every pixel (legend in the title) ;
  5. exploration surface (free joints, lamella NOT certified), Reader V3 single pass ;
  6. its control in inverted plane order.
Titles and the scale bar are outside the data."""
import sys, os, json
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from PIL import Image, ImageDraw, ImageFont
outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
ROWS = {-2: -950, -1: -300, 0: 350, 1: 1000, 2: 1602, 3: 2275, 4: 2931, 5: 3581, 6: 4231, 7: 4881}; HB = 340
def font(s, bold=False): return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf' % ('-Bold' if bold else ''), s)
def tone(a, lo=.2, hi=.7): t = (255 * (1 - np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0, 1))).astype(np.uint8); r = np.stack([t, t, t], -1); r[~np.isfinite(a)] = (206, 214, 226); return r
G = {}
for k in ('Gc', 'Gx'):
    g = np.load(f'{T0}/keep/{k}_geo.npz'); G[k] = dict(valid=g['valid'], status=g['status'], expo=g['expo'], ct=g['ct'], win=[int(t) for t in g['win']])
    for s in ('cons_rv3tta', 'rv3_o+00_reverse', 'rv3_o+00_forward'):
        f = f'{T0}/keep/{k}_{s}.npz'; G[k][s] = np.load(f)['array'].astype(np.float32) if os.path.exists(f) else None
Y0, Y1, X0, X1 = G['Gc']['win']
for r, yc in ROWS.items():
    a, b = yc - HB - Y0, yc + HB - Y0
    if b <= 20 or a >= Y1 - Y0: continue
    a = max(a, 0); b = min(b, Y1 - Y0); vc = G['Gc']['valid'][a:b]; vx = G['Gx']['valid'][a:b]
    if (vc.sum() + vx.sum()) * MM2 < 3: continue
    cols = np.nonzero((vc | vx).any(0))[0]; x0, x1 = max(cols.min() - 30, 0), min(cols.max() + 30, X1 - X0); sl = (slice(a, b), slice(x0, x1))
    ref = G['Gc']['cons_rv3tta'] if G['Gc']['cons_rv3tta'] is not None else G['Gc']['rv3_o+00_reverse']; m = ref[sl].copy(); e = G['Gc']['expo'][sl]; st = G['Gc']['status'][sl]
    p1 = tone(m); m2 = m.copy(); m2[(e < 2) | (e == 255)] = np.nan; p2 = tone(m2); p2[np.isfinite(m) & ~np.isfinite(m2)] = (232, 226, 206)
    ct = G['Gc']['ct'][sl].astype(np.float32); vv = G['Gc']['valid'][sl]; lo_, hi_ = (np.percentile(ct[vv][::5], [1, 99.5]) if vv.any() else (0, 255)); p3 = np.stack([np.clip((ct - lo_) / max(hi_ - lo_, 1), 0, 1) * 255] * 3, -1).astype(np.uint8); p3[~vv] = (206, 214, 226)
    p4 = np.full(m.shape + (3,), (206, 214, 226), np.uint8); air = (e == 2) | (e == 3)
    st = G['Gx']['status'][sl]; e = G['Gx']['expo'][sl]; air = (e == 2) | (e == 3)
    for codes, ca, cc in (((1,), (238, 238, 238), (196, 196, 196)), ((2, 5), (40, 150, 60), (40, 150, 60)), ((3,), (165, 215, 165), (165, 215, 165)), ((6,), (60, 115, 205), (60, 115, 205)), ((7,), (200, 70, 120), (200, 70, 120)), ((4,), (236, 222, 190), (236, 222, 190))):
        m_ = np.isin(st, codes); p4[m_ & air] = ca; p4[m_ & ~air] = cc
    p5 = tone(G['Gx']['rv3_o+00_reverse'][sl]); p6 = tone(G['Gx']['rv3_o+00_forward'][sl])
    titles = ['1. Reader V3 gelé (moyenne de 4 passes), ton linéaire 0,20 (blanc) – 0,70 (noir). Surface X5b + parties SOUTENUES (face mesurée, ancrée par un test de retour ou à moins de 1,9 mm de X5b ou d’une ancre). Gris-bleu : pas de surface.',
              '2. Le même, limité aux pixels dont la face est à l’air (beige : face sous contact, non montrée : le lecteur n’y est pas valide).',
              '3. CT 1–2 voxels sous la face (fibres du papyrus), parties soutenues.',
              '4. Origine (toute la surface suivie) : gris = X5b (gris foncé : sous contact) ; vert = face mesurée, soutenue ; vert pâle = portée par le feuilletage (contact) dans la partie soutenue ; bleu = face mesurée, NON soutenue ; beige = portée par le feuilletage ailleurs (pas une mesure).',
              '5. Toute la surface suivie par le feuilletage depuis X5b, y compris les parties NON soutenues et les parties portées (lamelle non prouvée). Reader V3, une passe.',
              '6. Témoin de la bande 5 : ordre des plans inversé.']
    panels = [p1, p2, p3, p4, p5, p6]; hh, ww = p1.shape[:2]; pad = 46; top = 110
    im = Image.new('RGB', (ww + 60, top + len(panels) * (hh + pad) + 90), (255, 255, 255)); d = ImageDraw.Draw(im)
    lab = ('rangée %d' % r) + ('' if 1 <= r <= 4 else ' (position attendue : pas de rangée mesurée ici ; pas moyen de 6,1 mm)')
    d.text((30, 14), 'PHerc0358, site B, feuille F1 — %s. Bande de ±3,2 mm autour de y = %d (repère de X5b), x de %d à %d. 1 px = 1 voxel = 9,362 µm. Rien n’est dessiné sur les données.' % (lab, yc, x0 + X0, x1 + X0), fill=(0, 0, 0), font=font(24, True))
    for i, (p, t) in enumerate(zip(panels, titles)):
        y = top + i * (hh + pad); d.text((30, y - 30), t, fill=(30, 30, 30), font=font(20)); im.paste(Image.fromarray(p), (30, y))
    yb = top + len(panels) * (hh + pad) + 10; d.rectangle([30, yb, 30 + 1068, yb + 8], fill=(0, 0, 0)); d.text((30 + 1068 + 14, yb - 12), '1 cm (nominal : 1068 px)', fill=(0, 0, 0), font=font(24, True))
    fn = os.path.join(outdir, 'PHerc0358_F1_geom_rangee_%s%d_sans_annotation.jpg' % ('m' if r < 0 else '', abs(r))); im.save(fn, quality=88); print('plate', fn, im.size)
