"""exam_image.py SPEC.json : static examination image from an ink map on a tifxyz surface: title, 1 cm bar measured in 3D,
row ticks in the margins, letter dimensions drawn beside (never over) the marks. Nothing is drawn on the map itself except thin brackets outside the boxes."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
sp = json.load(open(sys.argv[1])); UM = 9.362
a = np.load(sp['map'])['array'].astype(np.float32)
sg = np.load(sp['sgeom']); valid = sg['valid']
if 'Q' in sg.files: Q = sg['Q'].astype(np.float32)
else:
    tg = np.load(sp['tgeom']); Q = tg['P'].astype(np.float32) - (sg['hs'] - sp.get('half', 48))[None] * tg['N'].astype(np.float32)
Q = np.stack([ndi.gaussian_filter(Q[i], 2.0) for i in range(3)])
y0, y1, x0, x1 = sp['window']
def plen(p0, p1, n=400):
    ys = np.linspace(p0[0], p1[0], n); xs = np.linspace(p0[1], p1[1], n)
    pts = np.stack([ndi.map_coordinates(Q[i], [ys, xs], order=1) for i in range(3)], 1)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() * UM / 1000)
lo, hi = sp.get('lo', .2), sp.get('hi', .7)
t = (255 * (1 - np.clip((np.nan_to_num(a) - lo) / (hi - lo), 0, 1))).astype(np.uint8); v = np.isfinite(a) & valid
rgb = np.stack([t, t, t], -1); rgb[~v] = (214, 220, 228)
body = rgb[y0:y1, x0:x1]; H, W = body.shape[:2]
ml, mr, mt, mb = 150, 150, 110, 190 + 30 * (2 * len(sp.get('footer', [])) + 4)
im = Image.new('RGB', (W + ml + mr, H + mt + mb), (255, 255, 255)); im.paste(Image.fromarray(body), (ml, mt)); d = ImageDraw.Draw(im)
def font(s):
    try: return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', s)
    except Exception: return ImageFont.load_default()
d.text((30, 28), sp['title'], fill=(0, 0, 0), font=font(38))
d.rectangle([ml - 1, mt - 1, ml + W, mt + H], outline=(120, 120, 120))
# rows: ticks in both margins
for lab, yy in sp.get('rows', []):
    y = mt + yy - y0
    d.line([ml - 70, y, ml - 12, y], fill=(150, 80, 0), width=3); d.line([ml + W + 12, y, ml + W + 70, y], fill=(150, 80, 0), width=3)
    d.text((14, y - 40), lab, fill=(150, 80, 0), font=font(28))
if sp.get('frame'):
    fy0, fy1, fx0, fx1 = sp['frame']; d.rectangle([ml + fx0 - x0, mt + fy0 - y0, ml + fx1 - x0, mt + fy1 - y0], outline=(200, 60, 0), width=3)
    fyc = sp.get('frame_yc', (fy0 + fy1) / 2); fxc = sp.get('frame_xc', (fx0 + fx1) / 2); fw = plen((fyc, fx0), (fyc, fx1)); fh = plen((fy0, fxc), (fy1, fxc)); frame_mm = [fw, fh]
else: frame_mm = None
# scale bar: find pixel length whose 3D path is 10 mm along the central row of the window
yc = sp.get('bar_yc', (y0 + y1) // 2); xc = sp.get('bar_xc', (x0 + x1) // 2); L = 1068
for _ in range(6):
    mm = plen((yc, xc - L / 2), (yc, xc + L / 2)); L = L * 10.0 / mm
mm = plen((yc, xc - L / 2), (yc, xc + L / 2)); L = int(round(L))
xb = ml + (W - L) // 2; yb = mt + H + 50
d.rectangle([xb, yb, xb + L, yb + 8], fill=(0, 0, 0)); d.text((xb + L // 2 - 40, yb + 22), '1 cm', fill=(0, 0, 0), font=font(34))
dims = []; legend = []
col = (0, 90, 170)
for b in sp.get('letters', []):
    by0, by1, bx0, bx1 = b['box']; hmm = plen((by0, (bx0 + bx1) / 2), (by1, (bx0 + bx1) / 2)); wmm = plen(((by0 + by1) / 2, bx0), ((by0 + by1) / 2, bx1))
    dims.append(dict(id=b['id'], box=b['box'], height_mm=round(hmm, 2), width_mm=round(wmm, 2)))
    if b.get('draw', True):
        side = b.get('hside', 'left'); X = (ml + bx0 - x0 - 18) if side == 'left' else (ml + bx1 - x0 + 18); Y0 = mt + by0 - y0; Y1 = mt + by1 - y0
        d.line([X, Y0, X, Y1], fill=col, width=3); d.line([X - 7, Y0, X + 7, Y0], fill=col, width=3); d.line([X - 7, Y1, X + 7, Y1], fill=col, width=3)
        Y = mt + by1 - y0 + 18; X0 = ml + bx0 - x0; X1 = ml + bx1 - x0
        d.line([X0, Y, X1, Y], fill=col, width=3); d.line([X0, Y - 7, X0, Y + 7], fill=col, width=3); d.line([X1, Y - 7, X1, Y + 7], fill=col, width=3)
        d.text(((X0 + X1) // 2 - 8, Y + 8), str(b['id']), fill=col, font=font(26))
        legend.append('%s : hauteur %s mm, largeur %s mm' % (b['id'], ('%.1f' % hmm).replace('.', ','), ('%.1f' % wmm).replace('.', ',')))
import textwrap
lines = []
for para in (['Signes mesurés (crochets bleus, tracés hors des traits) — ' + ' ; '.join(legend)] * bool(legend) + sp.get('footer', [])): lines += textwrap.wrap(para, int((W + ml + mr - 60) / 12.6))
for i, line in enumerate(lines): d.text((30, mt + H + 150 + 30 * i), line, fill=(60, 60, 60), font=font(22))
im.save(sp['out'])
# window metric
wv = v[y0:y1, x0:x1]; st = 8
dr = (Q[:, y0 + st:y1:st, x0:x1:st] - Q[:, y0:y1 - st:st, x0:x1:st]); dc = (Q[:, y0:y1:st, x0 + st:x1:st] - Q[:, y0:y1:st, x0:x1 - st:st])
hh = min(dr.shape[1], dc.shape[1]); ww = min(dr.shape[2], dc.shape[2]); cr = np.cross(dc[:, :hh, :ww].transpose(1, 2, 0), dr[:, :hh, :ww].transpose(1, 2, 0))
vq = wv[::st, ::st][:hh, :ww]; area = float(np.linalg.norm(cr, axis=-1)[vq].sum() * (UM / 1000) ** 2)
rep = dict(out=sp['out'], window=sp['window'], window_px=[W, H], nominal_mm=[W * UM / 1000, H * UM / 1000], nominal_rect_cm2=W * H * (UM / 1e4) ** 2, area3d_valid_cm2=area / 100,
           bar_px=L, bar_mm_3d=mm, frame=sp.get('frame'), frame_mm_3d=frame_mm, frame_cm2_3d=(frame_mm[0] * frame_mm[1] / 100 if frame_mm else None), letters=dims, tone=[lo, hi], map=sp['map'])
json.dump(rep, open(sp['out'].replace('.png', '.json'), 'w'), indent=1); print(json.dumps(rep, indent=1)[:1500])
