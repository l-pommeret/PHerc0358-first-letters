"""w6_evidence.py : numbers and figures that back the submission image on the final mesh W6.
Per-sign responses of every reader and control, responses in the zone / rows / interlines / blank part of the same face,
agreement with the earlier surfaces W5 and W2 (3D correspondence), fibre direction of the CT against the rows, metric map of the zone."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageFont
from w6lib import *
from metriclib import cells, summary, cellmask, polygon_mask, path_mm

P, N, valid = geom(); H, W = valid.shape
sz = json.load(open(B + 'private/W6_signs_zone.json')); zone = sz['zone']; poly = np.array(zone['vertices_yx'])
M = np.load(B + 'keep/W6_masks.npz'); zm = M['zone']; support = M['support']; w2dom = M['w2dom']
font = lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', s)
TAGS = [('consensus (4 passes)', 'cons_rv3tta'), ('Reader V3 single', 'rv3_o+00_reverse'), ('Reader V3 reversed order', 'rv3_o+00_forward'), ('Reader V3 permuted planes', 'rv3_o+00_reverse_shuffle'),
        ('Reader V3 -2', 'rv3_o-02_reverse'), ('Reader V3 +2', 'rv3_o+02_reverse'), ('Reader V3 rot90', 'rv3_o+00_reverse_r90'),
        ('tube384', 'tube_o+00_reverse'), ('tube384 reversed', 'tube_o+00_forward'), ('u3d256', 'u3d_o+00_reverse'), ('u3d256 reversed', 'u3d_o+00_forward'),
        ('TRACE', 'trace_o+00_reverse'), ('TRACE reversed', 'trace_o+00_forward')]
maps = {t: np.nan_to_num(L('W6_' + t), nan=0.0) for _, t in TAGS}
# consensus of the four reversed-order passes (control with exactly the same averaging as the submitted map)
fw = [L('W6_' + t) for t in ['rv3_o+00_forward', 'rv3_o-02_forward', 'rv3_o+02_forward', 'rv3_o+00_forward_r90']]
fwc = np.nanmean(np.stack(fw), 0); np.savez_compressed(B + 'maps/W6_cons_rv3tta_FORWARD.npz', array=fwc.astype(np.float16)); maps['cons_FORWARD'] = np.nan_to_num(fwc, nan=0.0)
TAGS.insert(3, ('consensus of 4 reversed-order passes', 'cons_FORWARD'))
t5 = np.load(B + 'keep/transported_W5.npz')['array'].astype(np.float32); t2 = np.load(B + 'keep/transported_W2.npz')['array'].astype(np.float32)
def fill2(t):       # transported maps are defined on even pixels only
    o = t.copy(); o[1::2, :] = o[0:-1:2, :][:o[1::2, :].shape[0]]; o[:, 1::2] = o[:, 0:-1:2][:, :o[:, 1::2].shape[1]]; return o
t5 = fill2(t5)[:H, :W]; t2 = fill2(t2)[:H, :W]
cons = maps['cons_rv3tta']
res = dict(signs=[], zones={}, notes={})
for s in sz['signs']:
    m = M['hard%d' % s['n']]; row = dict(n=s['n'], row=s['row'], px=int(m.sum()))
    for lab, t in TAGS: row[lab] = round(float(maps[t][m].mean()), 3)
    row['frac>0.5 reversed order'] = round(float((maps['rv3_o+00_forward'][m] > .5).mean()), 4); row['frac>0.5 permuted'] = round(float((maps['rv3_o+00_reverse_shuffle'][m] > .5).mean()), 4)
    box = np.zeros((H, W), bool); y0, y1, x0, x1 = s['box05']; box[max(0, y0 - 30):y1 + 30, max(0, x0 - 30):x1 + 30] = True
    for nm, t in [('W5', t5), ('W2', t2)]:
        f = np.isfinite(t) & box; a = (cons > .5) & f; b = (t > .5) & f
        row['mean on %s (same 3D points)' % nm] = round(float(np.nanmean(t[m & np.isfinite(t)])), 3) if (m & np.isfinite(t)).any() else None
        row['dice with %s' % nm] = round(float(2 * (a & b).sum() / max(1, a.sum() + b.sum())), 3); row['covered by %s' % nm] = round(float(np.isfinite(t)[m].mean()), 3)
    res['signs'].append(row)
# zones: whole zone, rows (rectangles of the image), interlines inside the zone, blank part of the same face right of the rows
img = json.load(open(B + 'soumission_W6/final/%s.json' % NAME)); rr = {int(k): v['rect_chart_px_y0_y1_x0_x1'] for k, v in img['rows'].items()}
rowm = np.zeros((H, W), bool)
for r, (a, b, c, d) in rr.items(): rowm[a:b, c:d] = True
inter = np.zeros((H, W), bool)
for r in (1, 2, 3): inter[rr[r][1] + 20:rr[r + 1][0] - 20, :] = True
blank = np.zeros((H, W), bool); blank[600:3000, 2960:] = True; blank2 = np.zeros((H, W), bool); blank2[1650:3000, 2960:] = True
Z = {'zone': zm & valid, 'zone, rows': zm & valid & rowm, 'zone, interlines': zm & valid & inter, 'interlines, measured interface only': zm & valid & inter & support,
     'same face right of the rows (outside the zone)': blank & valid, 'same face right of the rows, measured interface only': blank & valid & support, 'same face right of rows 3 and 4 (below the isolated dot)': blank2 & valid, 'whole mesh': valid}
for k, m in Z.items():
    res['zones'][k] = dict(mm2=round(float(m.sum() * MM ** 2), 2), **{lab: round(float((maps[t][m] > .5).mean()), 5) for lab, t in TAGS}, **{'max ' + lab: round(float(maps[t][m].max()), 3) for lab, t in TAGS[:5]})
# reversed-order blobs inside the zone: how many, how big
labf, nf = ndi.label((maps['rv3_o+00_forward'] > .5) & zm); szf = ndi.sum(maps['rv3_o+00_forward'] > .5, labf, range(1, nf + 1)) if nf else []
res['notes']['reversed-order single pass: blobs > 0.5 inside the zone'] = dict(n=int(nf), sizes_px=sorted([int(x) for x in szf], reverse=True)[:12], largest_mm2=round(float(max(szf) * MM ** 2), 3) if nf else 0)
labc, nc = ndi.label((cons > .5) & zm); szc = ndi.sum(cons > .5, labc, range(1, nc + 1))
res['notes']['consensus: marks > 0.5 inside the zone'] = dict(n=int(nc), sizes_px=sorted([int(x) for x in szc], reverse=True)[:20])
labF, nF = ndi.label((maps['cons_FORWARD'] > .5) & zm); szF = ndi.sum(maps['cons_FORWARD'] > .5, labF, range(1, nF + 1)) if nF else []
res['notes']['consensus of reversed-order passes: blobs > 0.5 inside the zone'] = dict(n=int(nF), sizes_px=sorted([int(x) for x in szF], reverse=True)[:12])
# rows: slopes of tops and bottoms of the numbered signs, pitch
rows = {}
for s in sz['signs']:
    if s['n'] <= 11: rows.setdefault(s['row'], []).append(s)
geo = {}
for r, ss in rows.items():
    xs = np.array([(s['box05'][2] + s['box05'][3]) / 2 for s in ss]); tops = np.array([s['box05'][0] for s in ss]); bots = np.array([s['box05'][1] for s in ss])
    g = dict(n_signs=len(ss), top_median_px=float(np.median(tops)), bottom_median_px=float(np.median(bots)), height_mm_median=float(np.median([s['height_mm'] for s in ss])))
    if len(ss) >= 3: g['slope_of_tops_deg'] = round(float(np.degrees(np.arctan(np.polyfit(xs, tops, 1)[0]))), 2)
    geo[r] = g
res['rows'] = geo
tops = [geo[r]['top_median_px'] for r in sorted(geo)]; res['row_pitch_mm'] = [round(float((tops[i + 1] - tops[i]) * MM), 2) for i in range(len(tops) - 1)]
# fibre direction: structure tensor of the CT 1-2 voxels under the surface, inside the zone
stk = np.load(B + 'keep/W6_stack.npy', mmap_mode='r'); ct = (np.asarray(stk[13], np.float32) + np.asarray(stk[14], np.float32)) / 2
g = ndi.gaussian_filter(ct, 1.5); gy = ndi.sobel(g, 0); gx = ndi.sobel(g, 1)
def orient(mask, sig=12):
    Jxx = ndi.gaussian_filter(gx * gx, sig); Jyy = ndi.gaussian_filter(gy * gy, sig); Jxy = ndi.gaussian_filter(gx * gy, sig)
    th = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)        # direction of the dominant gradient; structures run perpendicular to it
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / np.maximum(Jxx + Jyy, 1e-6)
    line = np.degrees(th) + 90.0; line = (line + 90) % 180 - 90          # direction of the lines, in (-90, 90], 0 = horizontal
    m = mask & ndi.binary_erosion(valid, iterations=20)
    return line[m], coh[m]
line, coh = orient(zm & (cons < 0.4))
h, e = np.histogram(line, bins=np.arange(-90, 91, 1.0), weights=coh); c = (e[:-1] + e[1:]) / 2
hor = (np.abs(c) < 20); ver = (np.abs(np.abs(c) - 90) < 20)
def peak(sel, centre):
    cc = c[sel].copy(); cc = np.where(cc < centre - 90, cc + 180, cc); w = h[sel]; k = np.argmax(ndi.gaussian_filter1d(w, 2)); lo, hi = max(0, k - 6), k + 7
    return float((cc[lo:hi] * w[lo:hi]).sum() / w[lo:hi].sum())
res['fibres'] = dict(method='structure tensor (sigma 12 px) of the CT 1-2 voxels under the mesh, zone without the marks; direction of the lines, coherence-weighted histogram; image y is down, positive = descending to the right',
                     horizontal_family_peak_deg=round(peak(hor, 0), 2), vertical_family_peak_deg=round(peak(ver, 90), 2), share_within_20deg_of_horizontal=round(float(h[hor].sum() / h.sum()), 3),
                     share_within_20deg_of_vertical=round(float(h[ver].sum() / h.sum()), 3), mean_coherence=round(float(coh.mean()), 3))
# degenerate cells in the zone
c8 = cells(P, valid, 8, 2.0); zc = cellmask(zm & valid, 8) & c8['valid']; bad = zc & ((np.abs(c8['lx'] - 1) > .2) | (np.abs(c8['ly'] - 1) > .2))
allh = np.zeros((H, W), bool)
for s in sz['signs']: allh |= M['hard%d' % s['n']]
edt = ndi.distance_transform_edt(~allh); ys, xs = np.nonzero(bad)
res['notes']['zone cells outside +-20 %'] = dict(n=int(bad.sum()), positions_chart_yx=[[int(y * 8), int(x * 8)] for y, x in zip(ys, xs)][:40], min_distance_to_a_sign_mm=round(float(min([edt[min(H - 1, y * 8), min(W - 1, x * 8)] for y, x in zip(ys, xs)]) * MM), 2) if len(ys) else None)
bad10 = zc & ((np.abs(c8['lx'] - 1) > .1) | (np.abs(c8['ly'] - 1) > .1)); ys, xs = np.nonzero(bad10)
res['notes']['zone cells outside +-10 %'] = dict(n=int(bad10.sum()), min_distance_to_a_sign_mm=round(float(min([edt[min(H - 1, y * 8), min(W - 1, x * 8)] for y, x in zip(ys, xs)]) * MM), 2) if len(ys) else None,
                                                 within_1mm_of_a_sign=int(sum(edt[min(H - 1, y * 8), min(W - 1, x * 8)] * MM < 1.0 for y, x in zip(ys, xs))))
json.dump(res, open(B + 'private/W6_evidence.json', 'w'), indent=1)
for r in res['signs']: print(r)
for k, v in res['zones'].items(): print(k, v)
print(json.dumps(res['notes'])); print(res['rows'], res['row_pitch_mm']); print(res['fibres'])

# ---------------- figures
y0, y1, x0, x1 = img['window_chart_px_y0_y1_x0_x1']
def gray(a, lo=.2, hi=.7):
    t = (255 * (1 - np.clip((a - lo) / (hi - lo), 0, 1))).astype(np.uint8); rgb = np.stack([t, t, t], -1); rgb[~valid] = (206, 214, 226); return rgb[y0:y1, x0:x1]
def with_zone(arr, title, sc=0.33):
    im = Image.fromarray(arr); d = ImageDraw.Draw(im); p = [(float(x - x0), float(y - y0)) for y, x in poly]; d.line(p + [p[0]], fill=(0, 135, 60), width=5)
    im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS); o = Image.new('RGB', (im.width, im.height + 34), (255, 255, 255)); o.paste(im, (0, 34)); ImageDraw.Draw(o).text((4, 6), title, fill=(0, 0, 0), font=font(19)); return o
def sheet(items, ncol, out):
    ims = [with_zone(a, t) for t, a in items]; w, h = ims[0].size; nrow = (len(ims) + ncol - 1) // ncol
    S_ = Image.new('RGB', (ncol * (w + 8) + 8, nrow * (h + 8) + 8), (255, 255, 255))
    for i, im in enumerate(ims): S_.paste(im, (8 + (i % ncol) * (w + 8), 8 + (i // ncol) * (h + 8)))
    S_.save(out)
sheet([('Reader V3, consensus of 4 passes (submitted map)', gray(cons)), ('Reader V3, single pass', gray(maps['rv3_o+00_reverse'])), ('CONTROL: reversed depth order', gray(maps['rv3_o+00_forward'])),
       ('CONTROL: planes in random order', gray(maps['rv3_o+00_reverse_shuffle'])), ('tube384 (other model)', gray(maps['tube_o+00_reverse'])), ('u3d256 (other model)', gray(maps['u3d_o+00_reverse'])),
       ('TRACE (other model)', gray(maps['trace_o+00_reverse'])), ('CONTROL: consensus of 4 reversed-order passes', gray(maps['cons_FORWARD']))], 4, B + 'evidence/W6_readers_and_controls_same_window_same_tone.png')
sheet([('W6 (final mesh, this study)', gray(cons)), ('W5 (previous surface) at the same 3D points', gray(np.nan_to_num(t5, nan=0.2))), ('W2 (surface of the earlier draft) at the same 3D points', gray(np.nan_to_num(t2, nan=0.2)))], 3,
      B + 'evidence/W6_vs_W5_vs_W2_same_3D_points.png')
# metric map of the zone
dev = np.maximum(np.abs(c8['lx'] - 1), np.abs(c8['ly'] - 1)); dev[~c8['valid']] = np.nan
big = np.kron(np.nan_to_num(dev, nan=-1), np.ones((8, 8), np.float32))[:H, :W]; big = np.pad(big, ((0, H - big.shape[0]), (0, W - big.shape[1])), constant_values=-1)
rgb = np.full((H, W, 3), 255, np.uint8); k = np.clip(big / 0.2, 0, 1)
rgb[..., 0] = (255 * np.clip(2 * k, 0, 1)).astype(np.uint8) * (big >= 0) + 255 * (big < 0); rgb[..., 1] = (255 * np.clip(2 - 2 * k, 0, 1) * 0.85).astype(np.uint8) * (big >= 0) + 255 * (big < 0); rgb[..., 2] = 60 * (big >= 0) + 255 * (big < 0)
rgb[big < 0] = (206, 214, 226); ink = cons > 0.5; rgb[(ndi.binary_dilation(ink, iterations=3) & ~ink) & valid] = (0, 0, 0)
sup_edge = (~support & valid); rgb[sup_edge] = (0.75 * rgb[sup_edge] + 0.25 * np.array([90, 90, 255])).astype(np.uint8)
im = with_zone(rgb[y0:y1, x0:x1], 'Largest |stretch - 1| per 75-um cell: green 0 %, yellow 10 %, red >= 20 %. Bluish: interface interpolated. Black lines: marks.', sc=0.6)
im.save(B + 'evidence/W6_zone_distortion_map.png')
# fibre histogram figure
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7.5, 3.2)); ax.plot(c, h / h.max(), color='#2a6fb0', lw=1.5); ax.axvline(0, color='#c85f00', lw=1, ls='--'); ax.set_xlabel('direction of CT lines in the mesh chart (degrees; 0 = along the rows of writing)')
ax.set_ylabel('coherence-weighted share (max = 1)'); ax.set_xlim(-90, 90); ax.grid(alpha=.3); ax.set_title('Fibre directions of the CT in the zone: horizontal family at %.1f deg, vertical family at %.1f deg' % (res['fibres']['horizontal_family_peak_deg'], res['fibres']['vertical_family_peak_deg']), fontsize=9)
fig.tight_layout(); fig.savefig(B + 'evidence/W6_fibre_directions_vs_rows.png', dpi=150)
print('FIGURES_DONE')
