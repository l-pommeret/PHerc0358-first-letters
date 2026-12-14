"""plate_explo.py OUTDIR : plates of the strongest marks of the EXPLORATION surface (lamella not certified), nothing drawn on the data:
read order | inverted plane order | permuted planes | CT under the face | exposure (green = face in the air, pale = thin air, orange = under a joint, red = contact)."""
import sys, os
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from PIL import Image, ImageDraw, ImageFont
out = sys.argv[1]; g = np.load(f'{T0}/keep/Gx_geo.npz'); Y0, Y1, X0, X1 = [int(t) for t in g['win']]; valid = g['valid']; expo = g['expo']; ct = g['ct']; status = g['status']
L = lambda s: np.load(f'{T0}/keep/Gx_{s}.npz')['array'].astype(np.float32)
R, I, Pm = L('rv3_o+00_reverse'), L('rv3_o+00_forward'), L('rv3_o+00_reverse_shuffle')
def font(s, bold=False): return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf' % ('-Bold' if bold else ''), s)
def tone(a): t = (255 * (1 - np.clip((np.nan_to_num(a, nan=.2) - .2) / .5, 0, 1))).astype(np.uint8); r = np.stack([t, t, t], -1); r[~np.isfinite(a)] = (206, 214, 226); return r
for name, lab, (y0, y1, x0, x1) in (('a_droite_de_la_rangee_1', 'à droite de la rangée 1, 14 à 20 mm après son dernier signe', (550, 1500, 5350, 6750)), ('hauteur_rangee_m2', 'au-dessus de la feuille, à la hauteur où tomberait une rangée −2', (-1300, -450, 3200, 4150)), ('gauche_rangee_1', 'à gauche, hauteur de la rangée 1 (au-delà du flanc)', (500, 1400, -900, 100))):
    sl = (slice(y0 - Y0, y1 - Y0), slice(x0 - X0, x1 - X0)); v = valid[sl]; e = expo[sl]
    c = ct[sl].astype(np.float32); lo, hi = np.percentile(c[v][::3], [1, 99.5]); pc = np.stack([np.clip((c - lo) / max(hi - lo, 1), 0, 1) * 255] * 3, -1).astype(np.uint8); pc[~v] = (206, 214, 226)
    pe = np.full(v.shape + (3,), (206, 214, 226), np.uint8); pe[v & (status[sl] == 1)] = (235, 235, 235); nw = v & (status[sl] != 1); pe[nw & (e == 3)] = (70, 160, 70); pe[nw & (e == 2)] = (150, 200, 120); pe[nw & (e == 1)] = (230, 170, 80); pe[nw & (e == 0)] = (200, 90, 70)
    panels = [tone(R[sl]), tone(I[sl]), tone(Pm[sl]), pc, pe]; tt = ['Reader V3, ordre lu', 'témoin : ordre des plans inversé', 'témoin : plans mélangés', 'CT 1–2 voxels sous la face', 'exposition de la face']
    hh, ww = v.shape; pad = 24; im = Image.new('RGB', (len(panels) * (ww + pad) + pad, hh + 190), (255, 255, 255)); d = ImageDraw.Draw(im)
    d.text((pad, 12), 'PHerc0358, site B — EXPLORATION, lamelle NON certifiée (ce n’est pas, ou pas sûrement, la feuille F1) : %s.' % lab, fill=(0, 0, 0), font=font(26, True))
    d.text((pad, 50), 'Fenêtre y %d à %d, x %d à %d du repère de X5b. Reader V3 gelé, une passe, ton linéaire 0,20 (blanc) – 0,70 (noir). 1 px = 1 voxel. Rien n’est dessiné sur les données.' % (y0, y1, x0, x1), fill=(40, 40, 40), font=font(20))
    for i, (p, t) in enumerate(zip(panels, tt)): ox = pad + i * (ww + pad); im.paste(Image.fromarray(p), (ox, 120)); d.text((ox, 92), t, fill=(0, 0, 0), font=font(20))
    yb = 120 + hh + 22; d.rectangle([pad, yb, pad + 534, yb + 7], fill=(0, 0, 0)); d.text((pad + 548, yb - 10), '5 mm (nominal)', fill=(0, 0, 0), font=font(20, True))
    fn = os.path.join(out, 'PHerc0358_EXPLORATION_lamelle_non_certifiee_%s_sans_annotation.jpg' % name); im.save(fn, quality=90); print(fn, im.size)
