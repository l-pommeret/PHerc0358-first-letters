"""make_encre_seule.py : regenerate PHerc0358_siteB_F1_rangees_1_a_4_encre_seule.png from the X5c Reader V3 consensus map.
Usage: python make_encre_seule.py <PHerc0358_X5c_reader_maps_whole_chart_uint8.npz> <out.png> [font_dir]
Window y 700-3360, x 1180-4460 of the X5c chart (1 px = 1 voxel = 9.362 um); tone 0.20 (white) -> 0.70 (black);
off-surface (228, 231, 236); 1 cm bar = 1069 px (nominal). No stroke drawn, no letter written."""
import sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
maps, out = sys.argv[1], sys.argv[2]
FD = sys.argv[3] if len(sys.argv) > 3 else '/usr/share/fonts/truetype/dejavu'
Y0, Y1, X0, X1 = 700, 3360, 1180, 4460
z = np.load(maps)
m = z['cons_rv3tta'][Y0:Y1, X0:X1].astype(np.float32) / 255; v = z['valid'][Y0:Y1, X0:X1]
g = (255 * (1 - np.clip((m - 0.2) / 0.5, 0, 1))).astype(np.uint8)
body = np.stack([g, g, g], -1); body[~v] = (228, 231, 236)
h, w = g.shape
S = Image.new('RGB', (w + 120, h + 190), (255, 255, 255)); S.paste(Image.fromarray(body), (60, 60)); d = ImageDraw.Draw(S)
yb = h + 95
d.line([60, yb, 60 + 1069, yb], fill=(0, 0, 0), width=8)
d.text((60 + 1069 + 25, h + 75), '1 cm', fill=(0, 0, 0), font=ImageFont.truetype(FD + '/DejaVuSans-Bold.ttf', 34))
cap = ('PHerc0358, site B, feuille F1 (surface X5c), rangées 1 à 4. 1 px = 1 voxel = 9,362 µm. Aucun trait dessiné. '
       'Encre : Reader V3 gelé (moyenne de 4 passes), ton linéaire 0,20 (blanc) à 0,70 (noir).')
d.text((60, h + 125), cap, fill=(40, 40, 40), font=ImageFont.truetype(FD + '/DejaVuSans.ttf', 26))
S.save(out)
print(out, S.size)
