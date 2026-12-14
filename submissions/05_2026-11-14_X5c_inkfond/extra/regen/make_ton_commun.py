"""make_ton_commun.py : regenerate inkfond_held0841_A_encre_ton_commun.png from the inkfond_held0841_A map of the X5c window.
Usage: python make_ton_commun.py <inkfond_held0841_A_read.npz> <out.png> [font_dir]
The map covers y 700-3360, x 1180-4460 of the X5c chart (1 px = 1 voxel = 9.362 um); NaN = off surface (228, 231, 236);
tone 0.20 (white) -> 0.70 (black), common to all models; 1 cm bar = 1069 px (nominal). No stroke drawn, no letter written."""
import sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
src, out = sys.argv[1], sys.argv[2]
FD = sys.argv[3] if len(sys.argv) > 3 else '/usr/share/fonts/truetype/dejavu'
m = np.load(src)['array'].astype(np.float32); v = np.isfinite(m)
g = (255 * (1 - np.clip((np.nan_to_num(m, nan=0) - 0.2) / 0.5, 0, 1))).astype(np.uint8)
body = np.stack([g, g, g], -1); body[~v] = (228, 231, 236)
h, w = g.shape
S = Image.new('RGB', (w + 120, h + 200), (255, 255, 255)); S.paste(Image.fromarray(body), (60, 60)); d = ImageDraw.Draw(S)
yb = h + 95
d.line([60, yb, 60 + 1069, yb], fill=(0, 0, 0), width=8)
d.text((60 + 1069 + 25, h + 72), '1 cm', fill=(0, 0, 0), font=ImageFont.truetype(FD + '/DejaVuSans-Bold.ttf', 34))
cap = ('PHerc0358, site B, feuille F1 (X5c), rangées 1 à 4 ; 1 px = 1 voxel = 9,362 µm ; aucun trait dessiné. '
       'Modèle : inkfond_held0841_A. Ton commun à tous les modèles : 0,20 (blanc) à 0,70 (noir).')
d.text((60, h + 135), cap, fill=(30, 30, 30), font=ImageFont.truetype(FD + '/DejaVuSans.ttf', 26))
S.save(out)
print(out, S.size)
