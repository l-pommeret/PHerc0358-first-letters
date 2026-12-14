import sys, json, numpy as np
sys.dont_write_bytecode = True
from PIL import Image, ImageDraw, ImageFont
O = '/workdir/pommeret/ink0306/prix_out/fable0358_2/atlas_aligned/'
rows = json.load(open(O + 'summary.json')); key = sys.argv[1] if len(sys.argv) > 1 else 'stroke_mm2'; n = int(sys.argv[2]) if len(sys.argv) > 2 else 24; start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
rows.sort(key=lambda r: -(r[key] or 0)); sel = rows[start:start + n]
f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15); T = 400; cols = 6; rws = (len(sel) + cols - 1) // cols
sheet = Image.new('L', (cols * (T + 6), rws * (T + 26)), 255); d = ImageDraw.Draw(sheet)
for i, r in enumerate(sel):
    im = Image.open(O + r['name'] + '.png'); s = T / max(im.size); im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    x = (i % cols) * (T + 6); y = (i // cols) * (T + 26); sheet.paste(im, (x, y + 22))
    d.text((x + 2, y + 2), f"{start + i + 1} {r['name']} a{r['angle']:.0f} f{100 * r['frac']:.1f}/{100 * (r['frac_unaligned'] or 0):.1f} s{r['stroke_mm2']:.1f} {r['valid_mm2']:.0f}mm2", fill=0, font=f)
    print(start + i + 1, r['name'], 'angle', r['angle'], 'frac', r['frac'], 'unaligned', r['frac_unaligned'], 'stroke_mm2', r['stroke_mm2'], 'nstroke', r['nstroke'], 'valid_mm2', r['valid_mm2'])
sheet.save(O + f'_sheet_{key}_{start}.png'); print(sheet.size)
