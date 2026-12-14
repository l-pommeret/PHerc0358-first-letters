"""make_exam_image.py SPEC.json   (make_submission_image.py of fable0358_finale, generalised to any list of signs / rows)
Static image of an ink-prediction map rendered on the tifxyz mesh of PHerc0358 (site B), in the format asked by the First Letters Prize.

Inputs (all given in SPEC): the tifxyz mesh, the ink map computed on the CT stack rendered from that mesh, the CT stack itself (for the
fibre-visible panel), the list of sign search boxes and the zone polygon (both written by w6_zone.py from the same map and mesh).
Everything drawn is computed: sign extents = connected marks of the map above 0.5; lengths and the zone area are measured in 3D on the mesh;
the 1 cm bar is the pixel length whose 3D path on the mesh is 10 mm.  No stroke is drawn, restored or completed.  Every annotation line is
interrupted wherever it would come within 6 px of a mark of the map (prediction above 0.45), so that no annotation covers ink.

Panel A: ink prediction (grey scale, linear tone).  Panel B (optional): the same window of the CT at the surface (fibre-visible rendering)
with the prediction overlaid in translucent red.
SPEC keys: window (optional, added by fable0358_x5b: chart px y0, y1, x0, x1 ; default = the zone and its pad), mesh, map, stack, signs_zone (json), out, title, lo, hi, panel_b (bool), reference_map (map used for sign extents and ink-avoidance;
default = map), footer (list of lines), show_numbers (list of sign numbers to bracket)."""
import sys, os, json, textwrap
import numpy as np, tifffile
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
sys.dont_write_bytecode = True
UM = 9.362; MM = UM / 1000
sp = json.load(open(sys.argv[1]))


def font(s, bold=False):
    try: return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf' % ('-Bold' if bold else ''), s)
    except Exception: return ImageFont.load_default()


# ---- mesh -> per-pixel 3D positions (1 px = 1 voxel)
meta = json.load(open(os.path.join(sp['mesh'], 'meta.json'))); st = int(round(1 / float(meta['scale'][0])))
pm = np.stack([tifffile.imread(os.path.join(sp['mesh'], n + '.tif')) for n in 'zyx']).astype(np.float32); vm = np.all(pm > 0, axis=0); h, w = vm.shape
H, W = (h - 1) * st + 1, (w - 1) * st + 1
idx = ndi.distance_transform_edt(~vm, return_distances=False, return_indices=True); pf = pm[:, idx[0], idx[1]]
yy, xx = np.meshgrid(np.arange(H, dtype=np.float32) / st, np.arange(W, dtype=np.float32) / st, indexing='ij')
Q = np.stack([ndi.map_coordinates(pf[i], [yy, xx], order=1, mode='nearest') for i in range(3)])
valid = ndi.map_coordinates(vm.astype(np.float32), [yy, xx], order=1, mode='constant', cval=0) > 0.999
del yy, xx


def plen(p0, p1, n=400):
    """3D length (mm) of the straight chart segment p0 -> p1 ((y, x) px), measured on the mesh."""
    ys = np.linspace(p0[0], p1[0], n); xs = np.linspace(p0[1], p1[1], n)
    pts = np.stack([ndi.map_coordinates(Q[i], [ys, xs], order=1) for i in range(3)], 1)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() * MM)


a = np.load(sp['map'])['array'].astype(np.float32)[:H, :W]
ref = np.load(sp.get('reference_map', sp['map']))['array'].astype(np.float32)[:H, :W]; refz = np.nan_to_num(ref, nan=0.0)
sz = json.load(open(sp['signs_zone'])); zone = sz['zone']; poly = np.array(zone['vertices_yx'], float)
signs = [s for s in sz['signs'] if s.get('numbered', True) and s.get('in_zone', True) and s['n'] in sp.get('show_numbers', [t['n'] for t in sz['signs']])]
lo, hi = sp.get('lo', .2), sp.get('hi', .7)
pad = sp.get('pad', 100)
y0 = max(0, int(poly[:, 0].min()) - pad); y1 = min(H, int(poly[:, 0].max()) + pad); x0 = max(0, int(poly[:, 1].min()) - pad); x1 = min(W, int(poly[:, 1].max()) + pad)
if sp.get('window'): y0, y1, x0, x1 = [int(t) for t in sp['window']]      # option added by fable0358_x5b: same window as another image (chart px y0, y1, x0, x1)
hw, ww = y1 - y0, x1 - x0

# ---- panel A: prediction in grey
t = (255 * (1 - np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0, 1))).astype(np.uint8)
v = np.isfinite(a) & valid
rgbA = np.stack([t, t, t], -1); rgbA[~v] = (206, 214, 226)
bodyA = rgbA[y0:y1, x0:x1].copy()
panels = [bodyA]
if sp.get('panel_b', False):
    stk = np.load(sp['stack'], mmap_mode='r'); c = stk.shape[0] // 2
    ct = np.mean(np.stack([np.asarray(stk[c + k, y0:y1, x0:x1], dtype=np.float32) for k in sp.get('ct_planes', [1, 2, 3])]), 0)
    vv = v[y0:y1, x0:x1]; p1_, p99 = np.percentile(ct[vv], [1.0, 99.5]); g = np.clip((ct - p1_) / max(p99 - p1_, 1e-3), 0, 1) * 255
    bodyB = np.stack([g, g, g], -1); al = (np.clip((np.nan_to_num(a[y0:y1, x0:x1], nan=0) - 0.35) / 0.3, 0, 1) * 0.55)[..., None]
    bodyB = bodyB * (1 - al) + np.array([225, 20, 20], np.float32) * al; bodyB = bodyB.astype(np.uint8); bodyB[~vv] = (206, 214, 226)
    panels.append(bodyB)

# ---- annotation layers (drawn on a transparent overlay, then cut out near ink)
avoid = ndi.binary_dilation(refz > 0.45, iterations=6)[y0:y1, x0:x1]
COL_ROW = (200, 95, 0); COL_DIM = (0, 85, 175); COL_ZONE = (0, 135, 60)
ov = Image.new('RGBA', (ww, hw), (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
# zone outline
pz = [(float(x - x0), float(y - y0)) for y, x in poly]; d.line(pz + [pz[0]], fill=COL_ZONE + (255,), width=3, joint='curve')
# rows: thin rectangle around the marks of each row that lie inside the outlined area
# (row band = vertical extent of the numbered signs of the row; marks = connected parts of the prediction above 0.5, at least 1500 px)
from PIL import Image as _I, ImageDraw as _D
zm = _I.new('1', (W, H), 0); _D.Draw(zm).polygon([(float(x), float(y)) for y, x in poly], fill=1); zm = np.array(zm, bool)
lab5, n5 = ndi.label(refz > 0.5); sl5 = ndi.find_objects(lab5); sz5 = ndi.sum(refz > 0.5, lab5, range(1, n5 + 1)); cm5 = ndi.center_of_mass(refz > 0.5, lab5, range(1, n5 + 1))
rows = {}
for s in sz['signs']:
    if s.get('numbered', True) and s.get('in_zone', True): rows.setdefault(s['row'], []).append(s)
rowrect = {}
for r, ss in sorted(rows.items()):
    b0 = min(s['box05'][0] for s in ss); b1 = max(s['box05'][1] for s in ss)
    inrow = [sl5[i] for i in range(n5) if sz5[i] >= 1500 and b0 - 60 <= cm5[i][0] <= b1 + 60 and zm[int(cm5[i][0]), int(cm5[i][1])]]
    RP = sp.get('row_pad', 85); ry0 = min(b.start for b, _ in inrow) - RP; ry1 = max(b.stop for b, _ in inrow) + RP; rx0 = min(c.start for _, c in inrow) - RP; rx1 = max(c.stop for _, c in inrow) + RP
    rowrect[r] = [ry0, ry1, rx0, rx1]; d.rectangle([rx0 - x0, ry0 - y0, rx1 - x0, ry1 - y0], outline=COL_ROW + (255,), width=2)
# sign brackets
dims = []
for s in signs:
    by0, by1, bx0, bx1 = s['box05']; cy, cx = (by0 + by1) / 2, (bx0 + bx1) / 2
    hmm = plen((by0, cx), (by1, cx)); wmm = plen((cy, bx0), (cy, bx1))
    dims.append(dict(n=s['n'], row=s['row'], box_chart_px=[by0, by1, bx0, bx1], height_px=by1 - by0, width_px=bx1 - bx0, height_mm=round(hmm, 2), width_mm=round(wmm, 2), xyz_centre=s['xyz_centre']))
    # side of the vertical bracket: the one with the larger clearance to the nearest other mark (prediction above 0.45) in a 260-px strip
    lm = (refz[by0:by1, max(0, bx0 - 260):bx0 - 4] > 0.45).any(0); rm = (refz[by0:by1, bx1 + 4:bx1 + 260] > 0.45).any(0)
    cl = (np.argmax(lm[::-1]) if lm.any() else 999); cr = (np.argmax(rm) if rm.any() else 999)
    side = 'left' if cl >= cr else 'right'
    X = (bx0 - 22) if side == 'left' else (bx1 + 22)
    d.line([X - x0, by0 - y0, X - x0, by1 - y0], fill=COL_DIM + (255,), width=2)
    for Y in (by0, by1): d.line([X - 7 - x0, Y - y0, X + 7 - x0, Y - y0], fill=COL_DIM + (255,), width=2)
    # width bracket and number under the sign, or above it when the outline of the area passes within 95 px under the sign
    yy_ = min(H - 1, by1 + 95); below = bool(zm[yy_, int(bx0):int(bx1)].all())
    Y = (by1 + 22) if below else (by0 - 22)
    d.line([bx0 - x0, Y - y0, bx1 - x0, Y - y0], fill=COL_DIM + (255,), width=2)
    for X2 in (bx0, bx1): d.line([X2 - x0, Y - 7 - y0, X2 - x0, Y + 7 - y0], fill=COL_DIM + (255,), width=2)
    tx = str(s['n']); f = font(28, True); tw = d.textlength(tx, font=f)
    # number: next to the width bracket; if a mark of the prediction lies there (the number would be cut out), on the other side of the sign, else beside the height bracket
    cands = [(cx - x0 - tw / 2, (Y + 10 - y0) if below else (Y - 42 - y0)), (cx - x0 - tw / 2, (by0 - 50 - y0) if below else (by1 + 14 - y0)),
             ((X + 14 - x0) if side == 'right' else (X - 14 - tw - x0), cy - 16 - y0), ((bx1 + 14 - x0) if side == 'left' else (bx0 - 14 - tw - x0), cy - 16 - y0)]
    def free(px, py): a0, a1, b0, b1 = int(py) - 2, int(py) + 36, int(px) - 2, int(px + tw) + 3; return a0 >= 0 and b0 >= 0 and a1 < hw and b1 < ww and not avoid[a0:a1, b0:b1].any()
    px, py = next((c for c in cands if free(*c)), cands[0])
    d.text((px, py), tx, fill=COL_DIM + (255,), font=f)
ova = np.array(ov); drawn = ova[..., 3] > 0
covered_before = int((drawn & avoid).sum()); ova[avoid] = 0; ov = Image.fromarray(ova)
ink05 = (refz > 0.5)[y0:y1, x0:x1]; assert not ((ova[..., 3] > 0) & ink05).any(), 'annotation over ink'

# ---- layout
npan = len(panels); gap = 70; ml, mr, mt = 170, 60, 175
lines = []
leg = 'Signs (blue brackets beside the marks; height × width, pixels = voxels of 9.362 µm, millimetres measured in 3D on the mesh): ' + '; '.join(
    '%d: %d × %d px = %.2f × %.2f mm' % (dd['n'], dd['height_px'], dd['width_px'], dd['height_mm'], dd['width_mm']) for dd in dims)
paras = [leg] + sp.get('footer', [])
Wt = ml + npan * ww + (npan - 1) * gap + mr
for para in paras: lines += textwrap.wrap(para, int((Wt - 80) / 13.4)) + ['']
mb = 200 + 34 * len(lines)
im = Image.new('RGB', (Wt, mt + hw + mb), (255, 255, 255)); dr = ImageDraw.Draw(im)
fs = 40
while fs > 22 and dr.textlength(sp['title'], font=font(fs, True)) > Wt - 80: fs -= 1
dr.text((40, 26), sp['title'], fill=(0, 0, 0), font=font(fs, True))
if sp.get('subtitle'): dr.text((40, 82), sp['subtitle'], fill=(40, 40, 40), font=font(28))
for k, body in enumerate(panels):
    X0 = ml + k * (ww + gap); pim = Image.fromarray(body).convert('RGBA')
    if k == 0: pim = Image.alpha_composite(pim, ov)
    else:
        # panel B: only the row rectangles and the zone outline, same ink-avoidance
        ovb = Image.new('RGBA', (ww, hw), (0, 0, 0, 0)); db = ImageDraw.Draw(ovb); db.line(pz + [pz[0]], fill=COL_ZONE + (255,), width=3)
        for r, (ry0, ry1, rx0, rx1) in rowrect.items(): db.rectangle([rx0 - x0, ry0 - y0, rx1 - x0, ry1 - y0], outline=(255, 190, 60, 255), width=2)
        ob = np.array(ovb); ob[avoid] = 0; pim = Image.alpha_composite(pim, Image.fromarray(ob))
    im.paste(pim.convert('RGB'), (X0, mt)); dr.rectangle([X0 - 1, mt - 1, X0 + ww, mt + hw], outline=(110, 110, 110))
    pt = sp.get('panel_titles', ['A', 'B'])[k]; fp = 26
    while fp > 17 and dr.textlength(pt, font=font(fp)) > ww: fp -= 1
    dr.text((X0, mt - 40), pt, fill=(30, 30, 30), font=font(fp))
# row labels in the left margin
for r, (ry0, ry1, rx0, rx1) in rowrect.items():
    yc = mt + (ry0 + ry1) / 2 - y0; dr.text((28, yc - 18), 'row %d' % r, fill=COL_ROW, font=font(30, True)); dr.line([ml - 26, yc, ml - 6, yc], fill=COL_ROW, width=3)
# 1 cm bar under panel A: pixel length whose 3D path on the mesh (through the centre of the zone) is 10 mm
yc = int(round(poly[:, 0].mean())); xc = int(round(poly[:, 1].mean())); Lb = 1068.0
# the 10 mm are measured along a horizontal chart line that lies entirely on the mesh (no hole under it): the one nearest to the centre of the area
hv = ndi.uniform_filter1d(valid.astype(np.float32), 1240, axis=1) > 0.9999; cy_, cx_ = np.nonzero(hv & zm)
assert len(cy_), 'no fully valid line for the bar'
kbar = np.argmin((cy_ - yc) ** 2 + (cx_ - xc) ** 2); yc, xc = int(cy_[kbar]), int(cx_[kbar])
for _ in range(8):
    mmv = plen((yc, xc - Lb / 2), (yc, xc + Lb / 2)); Lb = Lb * 10.0 / mmv
mmv = plen((yc, xc - Lb / 2), (yc, xc + Lb / 2)); Lb = int(round(Lb))
xb = (ml + (ww - Lb) // 2) if npan > 1 else (ml + 80); yb = mt + hw + 46
dr.rectangle([xb, yb, xb + Lb, yb + 10], fill=(0, 0, 0)); dr.line([xb, yb - 10, xb, yb + 20], fill=(0, 0, 0), width=3); dr.line([xb + Lb, yb - 10, xb + Lb, yb + 20], fill=(0, 0, 0), width=3)
dr.text((xb + Lb // 2 - 42, yb + 24), '1 cm', fill=(0, 0, 0), font=font(38, True))
# colour key
kx = (ml + ww - 1000) if npan == 1 else (ml + ww + gap); ky = mt + hw + 40
for i, (col, txt) in enumerate([(COL_ZONE, 'single area of %.2f cm² (measured in 3D on the mesh)' % zone['area3d_cm2']), (COL_ROW, 'rows of writing (rectangle around each row)'), (COL_DIM, 'measured signs')]):
    dr.line([kx, ky + 16 + 38 * i, kx + 60, ky + 16 + 38 * i], fill=col, width=4); dr.text((kx + 74, ky + 38 * i), txt, fill=(40, 40, 40), font=font(26))
for i, line in enumerate(lines): dr.text((40, mt + hw + 185 + 34 * i), line, fill=(50, 50, 50), font=font(24))
im.save(sp['out'], optimize=True)
rep = dict(image=os.path.basename(sp['out']), mesh=os.path.basename(sp['mesh']), scroll='PHerc0358', volume='20250821151737', voxel_um=UM, map=os.path.basename(sp['map']), tone_white_black=[lo, hi],
           image_px=list(im.size), window_chart_px_y0_y1_x0_x1=[y0, y1, x0, x1], window_mm=[round(ww * MM, 2), round(hw * MM, 2)], panel_origin_px=[ml, mt],
           bar_px=Lb, bar_mm_3d=round(mmv, 4), bar_measured_on_chart_line_y_x0_x1=[yc, int(xc - Lb // 2), int(xc + Lb // 2)], zone=dict(vertices_chart_yx=zone['vertices_yx'], vertices_xyz=zone['vertices_xyz'], area3d_cm2=zone['area3d_cm2'], nominal_cm2=zone['nominal_cm2'],
                                                         on_mesh_fraction=zone['on_mesh_fraction'], margin_mm=zone['margin_mm']),
           rows={str(r): dict(rect_chart_px_y0_y1_x0_x1=[int(x) for x in rr]) for r, rr in rowrect.items()}, signs=dims,
           annotation_px_removed_near_ink=covered_before, annotation_px_over_ink_gt_0p5=0)
json.dump(rep, open(os.path.splitext(sp['out'])[0] + '.json', 'w'), indent=1); print(json.dumps(rep)[:600])
