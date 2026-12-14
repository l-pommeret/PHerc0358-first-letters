"""make_global_image.py SPEC.json : image of an unrolled surface in the format of the submission image (panel A = ink prediction in grey, linear tone ;
panel B = CT 1-2 voxels under the surface with the prediction overlaid in red ; optional panel C = origin and exposure of every pixel), with the 4-cm2 area of
the submission outlined, the rows numbered in the margin and a 1 cm bar measured in 3-D on the surface.  Nothing is drawn, restored or completed on the data:
the only lines are the outline of the area (interrupted near ink), the row labels (in the margin) and the bar (under the panel).
SPEC: chart, stack, map, expo (optional), out, title, subtitle, footer[], scale (int, canvas px per image px), window (optional chart px y0,y1,x0,x1),
      lo, hi, panel_b, panel_c, air_only (mask the pixels that are not open or thin air), rows {label: chart y}, zone (list of chart y,x), mask_key."""
import sys, os, json, textwrap
sys.dont_write_bytecode = True
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
MM = 9.362e-3
sp = json.load(open(sys.argv[1])); sc = int(sp.get('scale', 2)); lo, hi = sp.get('lo', .2), sp.get('hi', .7)
def font(s, bold=False):
    try: return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf' % ('-Bold' if bold else ''), s)
    except Exception: return ImageFont.load_default()
if sp.get('geo'):      # global canvas assembled by assemble_maps.py
    g = np.load(sp['geo']); V = g['valid']; win = [int(t) for t in g['win']]; P = g['P']; status = g['status']; expo = g['expo']; ctimg = g['ct']
else:
    g = np.load(sp['chart']); V = g['valid']; win = [int(t) for t in g['win']]; P = g['P']; cls0 = g['cls']; filled = g['filled'] if 'filled' in g.files else np.zeros_like(V); ctimg = None
    status = np.where(V, np.where((cls0 == 0) & ~filled, 1, 2), 0).astype(np.uint8); expo = np.load(sp['expo'])['cls'] if sp.get('expo') else None
H, W = V.shape; Y0, X0 = win[0], win[2]
a = np.load(sp['map'])['array'].astype(np.float32); a[~V] = np.nan
if sp.get('only_status'): a[~np.isin(status, sp['only_status'])] = np.nan; V = V & np.isin(status, sp['only_status'])
if sp.get('air_only') and expo is not None: a[(expo < 2) | (expo == 255)] = np.nan
if sp.get('window'): y0, y1, x0, x1 = [int(t) for t in sp['window']]; y0 -= Y0; y1 -= Y0; x0 -= X0; x1 -= X0
else:
    ys, xs = np.nonzero(V); pad = 60; y0, y1, x0, x1 = max(0, ys.min() - pad), min(H, ys.max() + pad), max(0, xs.min() - pad), min(W, xs.max() + pad)
y0 = max(0, y0); x0 = max(0, x0); y1 = min(H, y1); x1 = min(W, x1)
def down(img):
    if sc == 1: return img
    h, w = (img.shape[0] // sc) * sc, (img.shape[1] // sc) * sc; return img[:h, :w].reshape(h // sc, sc, w // sc, sc, -1).mean((1, 3)).astype(np.uint8)
# panel A
t = (255 * (1 - np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0, 1))).astype(np.uint8); v = np.isfinite(a)
rgbA = np.stack([t, t, t], -1); rgbA[~v] = (206, 214, 226)
if sp.get('air_only') and expo is not None: rgbA[V & ~v] = (232, 226, 206)        # surface followed under contact: not shown (the reader is not valid there)
A = down(rgbA[y0:y1, x0:x1]); hw, ww = A.shape[:2]
panels = [('A', A)]
# panel B
if sp.get('panel_b', True):
    if ctimg is not None: ct = ctimg[y0:y1, x0:x1].astype(np.float32)
    else: st = np.load(sp['stack'], mmap_mode='r'); c = st.shape[0] // 2; ct = (np.asarray(st[c + 1, y0:y1, x0:x1]).astype(np.float32) + np.asarray(st[c + 2, y0:y1, x0:x1])) / 2
    vv = V[y0:y1, x0:x1]; p1, p99 = np.percentile(ct[vv][::7], [1, 99.5]); gct = np.clip((ct - p1) / (p99 - p1), 0, 1); B = np.stack([gct * 255] * 3, -1)
    al = np.clip((np.nan_to_num(a[y0:y1, x0:x1], nan=0) - 0.35) / 0.25, 0, 1)[..., None] * 0.6; B = B * (1 - al) + np.array([225, 40, 40]) * al; B[~vv] = (206, 214, 226); panels.append(('B', down(B.astype(np.uint8))))
# panel C: origin / exposure
if sp.get('panel_c', True) and expo is not None:
    C = np.full((H, W, 3), (206, 214, 226), np.uint8); air = (expo == 2) | (expo == 3)
    for codes, ca, cc in (((1,), (238, 238, 238), (196, 196, 196)), ((2, 5), (40, 150, 60), (40, 150, 60)), ((3,), (165, 215, 165), (165, 215, 165)), ((6,), (60, 115, 205), (60, 115, 205)), ((7,), (200, 70, 120), (200, 70, 120)), ((4,), (236, 222, 190), (236, 222, 190))):
        m_ = V & np.isin(status, codes); C[m_ & air] = ca; C[m_ & ~air] = cc
    panels.append(('C', down(C[y0:y1, x0:x1])))
# zone outline on A and B (interrupted near ink)
zone = np.array(sp.get('zone', []), float)
def draw_zone(arr):
    if not len(zone): return arr
    im = Image.fromarray(arr); d = ImageDraw.Draw(im); pts = [((x - X0 - x0) / sc, (y - Y0 - y0) / sc) for y, x in zone]; ov = Image.new('L', im.size, 0); do = ImageDraw.Draw(ov); do.line(pts + [pts[0]], fill=255, width=max(2, 4 // sc + 1))
    m = np.asarray(ov) > 0; ink = ndi.binary_dilation(np.nan_to_num(a[y0:y1, x0:x1], nan=0)[::sc, ::sc][:m.shape[0], :m.shape[1]] > 0.45, iterations=max(2, 6 // sc)); mm = np.zeros_like(m); mm[:ink.shape[0], :ink.shape[1]] = m[:ink.shape[0], :ink.shape[1]] & ~ink
    out = arr.copy(); out[mm] = (20, 140, 70); return out
panels = [(k, draw_zone(p) if k in ('A', 'B') else p) for k, p in panels]
# 1 cm bar measured in 3D along a chart line through the middle of the old surface
yb = int(np.clip(2364 - Y0, 0, H - 1)); xs = np.nonzero(V[yb])[0]; xa = int(np.clip(2522 - X0, xs.min(), xs.max())); cum = 0.0; xb = xa
while xb < xs.max() - 1 and cum < 10.0:
    if V[yb, xb] and V[yb, xb + 1]: cum += float(np.linalg.norm(P[:, yb, xb + 1] - P[:, yb, xb])) * MM
    else: cum += MM
    xb += 1
bar = (xb - xa) / sc
# canvas
ml, mt, gap = 150, 150, 60; fs = 26; foot = []
for line in sp.get('footer', []): foot += textwrap.wrap(line, width=int((ml + len(panels) * (ww + gap)) / (fs * 0.56))) + ['']
Wc = ml + len(panels) * (ww + gap); Hc = mt + hw + 150 + len(foot) * (fs + 8) + 40
im = Image.new('RGB', (Wc, Hc), (255, 255, 255)); d = ImageDraw.Draw(im)
d.text((30, 20), sp.get('title', ''), fill=(0, 0, 0), font=font(40, True)); d.text((30, 75), sp.get('subtitle', ''), fill=(40, 40, 40), font=font(26))
pt = sp.get('panel_titles', {})
for i, (k, p) in enumerate(panels):
    ox = ml + i * (ww + gap); im.paste(Image.fromarray(p), (ox, mt)); d.rectangle([ox - 1, mt - 1, ox + ww, mt + hw], outline=(120, 120, 120)); d.text((ox, mt - 34), pt.get(k, k), fill=(0, 0, 0), font=font(22))
for lab, yc in sp.get('rows', {}).items():
    y = (float(yc) - Y0 - y0) / sc
    if 0 <= y < hw: d.text((12, mt + y - 14), lab, fill=(190, 90, 0), font=font(24, True)); d.line([ml - 14, mt + y, ml - 3, mt + y], fill=(190, 90, 0), width=3)
by = mt + hw + 40; d.rectangle([ml, by, ml + bar, by + 8], fill=(0, 0, 0)); d.text((ml + bar + 16, by - 14), '1 cm (10 mm measured in 3D along the surface)', fill=(0, 0, 0), font=font(26, True))
lg = sp.get('legend', [])
for i, (col, txt) in enumerate(lg): d.rectangle([ml + 900 + i * 520, by - 6, ml + 930 + i * 520, by + 18], fill=tuple(col)); d.text((ml + 940 + i * 520, by - 10), txt, fill=(0, 0, 0), font=font(22))
y = by + 70
for line in foot: d.text((30, y), line, fill=(30, 30, 30), font=font(fs)); y += fs + 8
im.save(sp['out']);
if sp.get('jpg'): im.save(sp['jpg'], quality=90)
json.dump(dict(image=os.path.basename(sp['out']), window_chart_px_y0_y1_x0_x1=[int(y0 + Y0), int(y1 + Y0), int(x0 + X0), int(x1 + X0)], scale_canvas_px_per_image_px=sc, bar_px=float(bar), bar_mm_3d=round(cum, 3), tone_white_black=[lo, hi], zone_vertices_chart_yx=zone.tolist(), rows=sp.get('rows', {}), image_px=[Wc, Hc]), open(os.path.splitext(sp['out'])[0] + '.json', 'w'), indent=1)
print('IMAGE', sp['out'], (Wc, Hc), 'bar px %.1f' % bar)
