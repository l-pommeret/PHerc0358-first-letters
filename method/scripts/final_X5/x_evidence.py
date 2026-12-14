"""x_evidence.py TAG NAME : numbers and figures that back the examination image on the final joined mesh (adapted from w6_evidence.py of fable0358_finale).
Per-sign responses of every reader and control, responses in the area / rows / interlines / per patch (W5, flank, hinge strip), agreement with the earlier
surfaces W6 (fable0358_finale) and WL (fable0358_avantbeta) at the same 3D points, alignment of the signs of the flank with the rows of W5,
fibre direction of the CT against the rows on each patch, metric map of the area."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageFont
from xlib import *
from metriclib import cells, summary, cellmask, polygon_mask, path_mm

TAG, NAME = sys.argv[1], sys.argv[2]
P, N, valid = geom(TAG); H, W = valid.shape
sz = json.load(open(B + 'private/%s_signs_zone.json' % TAG)); zone = sz['zone']; poly = np.array(zone['vertices_yx'])
M = np.load(B + 'keep/%s_masks.npz' % TAG); zm = M['zone']; support = M['support']; src = M['src']
font = lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', s)
TAGS = [('consensus (4 passes)', 'cons_rv3tta'), ('Reader V3 single', 'rv3_o+00_reverse'), ('Reader V3 reversed order', 'rv3_o+00_forward'), ('Reader V3 permuted planes', 'rv3_o+00_reverse_shuffle'),
        ('Reader V3 -2', 'rv3_o-02_reverse'), ('Reader V3 +2', 'rv3_o+02_reverse'), ('Reader V3 rot90', 'rv3_o+00_reverse_r90'), ('Reader V3 -4', 'rv3_o-04_reverse'), ('Reader V3 +4', 'rv3_o+04_reverse'),
        ('tube384', 'tube_o+00_reverse'), ('tube384 reversed', 'tube_o+00_forward'), ('u3d256', 'u3d_o+00_reverse'), ('u3d256 reversed', 'u3d_o+00_forward'),
        ('TRACE', 'trace_o+00_reverse'), ('TRACE reversed', 'trace_o+00_forward')]
TAGS = [(l, t) for l, t in TAGS if os.path.exists(B + 'maps/%s_%s.npz' % (TAG, t))]
maps = {t: np.nan_to_num(L('%s_%s' % (TAG, t)), nan=0.0)[:H, :W] for _, t in TAGS}
fwt = [t for t in ['rv3_o+00_forward', 'rv3_o-02_forward', 'rv3_o+02_forward', 'rv3_o+00_forward_r90'] if os.path.exists(B + 'maps/%s_%s.npz' % (TAG, t))]
if len(fwt) == 4:
    fwc = np.nanmean(np.stack([L('%s_%s' % (TAG, t))[:H, :W] for t in fwt]), 0); (None if os.path.exists(B + 'maps/%s_cons_rv3tta_FORWARD.npz' % TAG) else np.savez_compressed(B + 'maps/%s_cons_rv3tta_FORWARD.npz' % TAG, array=fwc.astype(np.float16))); maps['cons_FORWARD'] = np.nan_to_num(fwc, nan=0.0)
    TAGS.insert(3, ('consensus of 4 reversed-order passes', 'cons_FORWARD'))
# strict variant: minimum over five depths (a pixel is dark only if the five depths agree)
d5 = ['rv3_o-04_reverse', 'rv3_o-02_reverse', 'rv3_o+00_reverse', 'rv3_o+02_reverse', 'rv3_o+04_reverse']
if all(t in maps for t in d5):
    mn = np.min(np.stack([maps[t] for t in d5]), 0); (None if os.path.exists(B + 'maps/%s_min5_rv3.npz' % TAG) else np.savez_compressed(B + 'maps/%s_min5_rv3.npz' % TAG, array=np.where(valid, mn, np.nan).astype(np.float16))); maps['min5'] = mn; TAGS.append(('Reader V3 minimum over 5 depths', 'min5'))
cons = maps['cons_rv3tta']
# earlier surfaces at the same 3D points
def earlier(path_map, P_, V_, name):
    f = B + 'keep/transported_%s_on_%s.npz' % (name, TAG)
    if not os.path.exists(f):
        m = np.load(path_map)['array'].astype(np.float32); hh, ww = min(m.shape[0], V_.shape[0]), min(m.shape[1], V_.shape[1])
        t = transport(m[:hh, :ww], P_[:, :hh, :ww], V_[:hh, :ww], P, valid, st=2); np.savez_compressed(f, array=t.astype(np.float16))
    t = np.load(f)['array'].astype(np.float32); o = t.copy(); o[1::2, :] = o[0:-1:2, :][:o[1::2, :].shape[0]]; o[:, 1::2] = o[:, 0:-1:2][:, :o[:, 1::2].shape[1]]; return o
g6 = np.load(PO + 'fable0358_finale/keep/W6_meshchart.npz'); t6 = earlier(PO + 'fable0358_finale/maps/W6_cons_rv3tta.npz', g6['P'].astype(np.float32), g6['valid'], 'W6')
gl = np.load(PO + 'fable0358_avantbeta/keep/WL_geom.npz'); tl = earlier(PO + 'fable0358_avantbeta/maps/WL_cons_rv3tta.npz', gl['Q'].astype(np.float32), gl['valid'], 'WL')
gx = np.load(PO + 'fable0358_flanc/keep/XF_meshchart.npz'); tx = earlier(PO + 'fable0358_flanc/maps/XF_cons_rv3tta.npz', gx['P'].astype(np.float32), gx['valid'], 'X1'); g3 = np.load(PO + 'fable0358_flanc2/keep/XG_meshchart.npz'); t3 = earlier(PO + 'fable0358_flanc2/maps/XG_cons_rv3tta.npz', g3['P'].astype(np.float32), g3['valid'], 'X3'); del g6, gl, gx, g3
res = dict(surface=TAG, mesh=NAME, signs=[], zones={}, notes={})
for nm, t in [('W6', t6), ('WL', tl), ('X1', tx), ('X3', t3)]:
    f = np.isfinite(t) & valid; res['notes']['agreement with %s at the same 3D points' % nm] = dict(common_mm2=round(float(f.sum() * MM ** 2), 1), correlation=round(float(np.corrcoef(t[f], cons[f])[0, 1]), 4),
                                                                                                    dice_gt_0p5=round(float(2 * ((t[f] > .5) & (cons[f] > .5)).sum() / max(1, (t[f] > .5).sum() + (cons[f] > .5).sum())), 4))
edge_d = ndi.distance_transform_edt(valid)
for s in sz['signs']:
    m = M['hard%d' % s['n']]; row = dict(n=s['n'], row=s['row'], px=int(m.sum()), patch=s['patch'], distance_to_no_surface_mm=round(float(edge_d[m].min() * MM), 2), on_measured_interface=round(float(support[m].mean()), 3))
    for lab, t in TAGS: row[lab] = round(float(maps[t][m].mean()), 3)
    row['frac>0.5 reversed order'] = round(float((maps['rv3_o+00_forward'][m] > .5).mean()), 4); row['frac>0.5 permuted'] = round(float((maps['rv3_o+00_reverse_shuffle'][m] > .5).mean()), 4)
    box = np.zeros((H, W), bool); y0, y1, x0, x1 = s['box05']; box[max(0, y0 - 30):y1 + 30, max(0, x0 - 30):x1 + 30] = True
    for nm, t in [('W6', t6), ('WL', tl), ('X1', tx), ('X3', t3)]:
        f = np.isfinite(t) & box; a = (cons > .5) & f; b = (t > .5) & f; cov = float(np.isfinite(t)[m].mean()); row['covered by %s' % nm] = round(cov, 3)
        row['dice with %s' % nm] = round(float(2 * (a & b).sum() / max(1, a.sum() + b.sum())), 3) if cov > 0.5 else None
    res['signs'].append(row)
# zones
img = json.load(open(B + 'examen/%s.json' % NAME)); rr = {int(k): v['rect_chart_px_y0_y1_x0_x1'] for k, v in img['rows'].items()}
rowm = np.zeros((H, W), bool)
for r, (a, b, c, d) in rr.items(): rowm[max(0, a):b, max(0, c):d] = True
inter = np.zeros((H, W), bool); rk = sorted(rr)
for i in range(len(rk) - 1): inter[rr[rk[i]][1] + 20:rr[rk[i + 1]][0] - 20, :] = True
Z = {'area': zm & valid, 'area, rows': zm & valid & rowm, 'area, interlines': zm & valid & inter, 'area, interlines, measured interface only': zm & valid & inter & support,
     'area, part on W5': zm & valid & (src == 1), 'area, part on the flank': zm & valid & (src == 2), 'area, hinge strip': zm & valid & (src == 3),
     'area, flank, rows': zm & valid & (src == 2) & rowm, 'area, flank, interlines': zm & valid & (src == 2) & inter, 'whole mesh': valid, 'whole mesh, flank': valid & (src == 2), 'whole mesh, W5': valid & (src == 1)}
for k, m in Z.items():
    if m.sum() == 0: continue
    res['zones'][k] = dict(mm2=round(float(m.sum() * MM ** 2), 2), **{lab: round(float((maps[t][m] > .5).mean()), 5) for lab, t in TAGS}, **{'max ' + lab: round(float(maps[t][m].max()), 3) for lab, t in TAGS[:5]})
for lab, t in [('reversed-order single pass', 'rv3_o+00_forward'), ('consensus of reversed-order passes', 'cons_FORWARD'), ('permuted planes', 'rv3_o+00_reverse_shuffle')]:
    if t not in maps: continue
    labf, nf = ndi.label((maps[t] > .5) & zm); szf = ndi.sum(maps[t] > .5, labf, range(1, nf + 1)) if nf else []
    res['notes']['%s: blobs > 0.5 inside the area' % lab] = dict(n=int(nf), sizes_px=sorted([int(x) for x in szf], reverse=True)[:12], largest_mm2=round(float(max(szf) * MM ** 2), 3) if nf else 0, max=round(float(maps[t][zm].max()), 3))
labc, nc = ndi.label((cons > .5) & zm); szc = ndi.sum(cons > .5, labc, range(1, nc + 1))
res['notes']['consensus: marks > 0.5 inside the area'] = dict(n=int(nc), sizes_px=sorted([int(x) for x in szc], reverse=True)[:30])
# rows: tops and bottoms of the numbered signs ; do the signs of the flank sit on the rows of W5 ?
rows = {}
for s in sz['signs']:
    if s.get('numbered', True) and s.get('in_zone', True): rows.setdefault(s['row'], []).append(s)
geo = {}
for r, ss in rows.items():
    xs = np.array([(s['box05'][2] + s['box05'][3]) / 2 for s in ss]); tops = np.array([s['box05'][0] for s in ss]); bots = np.array([s['box05'][1] for s in ss])
    g = dict(n_signs=len(ss), signs=[s['n'] for s in ss], tops_px=[int(v) for v in tops], bottoms_px=[int(v) for v in bots], top_median_px=float(np.median(tops)), bottom_median_px=float(np.median(bots)), height_mm_median=float(np.median([s['height_mm'] for s in ss])))
    if len(ss) >= 3: g['slope_of_tops_deg'] = round(float(np.degrees(np.arctan(np.polyfit(xs, tops, 1)[0]))), 2); g['slope_of_bottoms_deg'] = round(float(np.degrees(np.arctan(np.polyfit(xs, bots, 1)[0]))), 2)
    w5 = [s for s in ss if s['patch'] == 'W5']; fl = [s for s in ss if s['patch'] != 'W5']
    if w5 and fl:
        g['flank_signs_vs_W5_signs'] = [dict(n=s['n'], top_minus_median_top_of_W5_signs_mm=round(float((s['box05'][0] - np.median([t['box05'][0] for t in w5])) * MM), 2),
                                            bottom_minus_median_bottom_of_W5_signs_mm=round(float((s['box05'][1] - np.median([t['box05'][1] for t in w5])) * MM), 2)) for s in fl]
    geo[r] = g
res['rows'] = geo; rk2 = sorted(geo); tops = [geo[r]['top_median_px'] for r in rk2]; res['row_pitch_mm'] = [round(float((tops[i + 1] - tops[i]) * MM), 2) for i in range(len(tops) - 1)]
# fibre direction: structure tensor of the CT 1-2 voxels under the surface, per patch
stk = np.load(B + 'keep/%s_stack.npy' % TAG, mmap_mode='r'); ct = (np.asarray(stk[13], np.float32) + np.asarray(stk[14], np.float32)) / 2
g = ndi.gaussian_filter(ct, 1.5); gy = ndi.sobel(g, 0); gx = ndi.sobel(g, 1); sig = 12
Jxx = ndi.gaussian_filter(gx * gx, sig); Jyy = ndi.gaussian_filter(gy * gy, sig); Jxy = ndi.gaussian_filter(gx * gy, sig)
th = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy); coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / np.maximum(Jxx + Jyy, 1e-6); line = np.degrees(th) + 90.0; line = (line + 90) % 180 - 90
ero = ndi.binary_erosion(valid, iterations=20); c = (np.arange(-90, 90, 1.0) + 0.5); fib = {}; hist = {}
def peak(h, sel, centre):
    cc = c[sel].copy(); w = h[sel]; k = np.argmax(ndi.gaussian_filter1d(w, 2)); lo, hi = max(0, k - 6), k + 7; return float((cc[lo:hi] * w[lo:hi]).sum() / w[lo:hi].sum())
for lab, m in [('area', zm), ('area, W5 part', zm & (src == 1)), ('area, flank part', zm & (src == 2)), ('whole flank', src == 2)]:
    mm_ = m & ero & (cons < 0.4)
    if mm_.sum() < 5000: continue
    h, e = np.histogram(line[mm_], bins=np.arange(-90, 91, 1.0), weights=coh[mm_]); hor = np.abs(c) < 20; ver = np.abs(np.abs(c) - 90) < 20; hist[lab] = h
    fib[lab] = dict(horizontal_family_peak_deg=round(peak(h, hor, 0), 2), share_within_20deg_of_horizontal=round(float(h[hor].sum() / h.sum()), 3), share_within_20deg_of_vertical=round(float(h[ver].sum() / h.sum()), 3),
                    strongest_direction_deg=round(float(c[np.argmax(ndi.gaussian_filter1d(h, 2, mode='wrap'))]), 1), mean_coherence=round(float(coh[mm_].mean()), 3))
res['fibres'] = dict(method='structure tensor (sigma 12 px) of the CT 1-2 voxels under the mesh, marks excluded; direction of the lines, coherence-weighted histogram; 0 = along the rows, positive = descending to the right', **fib)
# cells
c8 = cells(P, valid, 8, 2.0); zc = cellmask(zm & valid, 8) & c8['valid']; allh = np.zeros((H, W), bool)
for s in sz['signs']: allh |= M['hard%d' % s['n']]
edt = ndi.distance_transform_edt(~allh)
for thr, lab in [(.2, '20'), (.1, '10')]:
    bad = zc & ((np.abs(c8['lx'] - 1) > thr) | (np.abs(c8['ly'] - 1) > thr)); ys, xs = np.nonzero(bad); dd = [edt[min(H - 1, y * 8), min(W - 1, x * 8)] * MM for y, x in zip(ys, xs)]
    res['notes']['area cells outside +-%s %%' % lab] = dict(n=int(bad.sum()), of=int(zc.sum()), min_distance_to_a_sign_mm=round(float(min(dd)), 2) if dd else None, within_1mm_of_a_sign=int(sum(d < 1.0 for d in dd)), under_a_sign=int(sum(d == 0 for d in dd)))
json.dump(res, open(B + 'private/%s_evidence.json' % TAG, 'w'), indent=1)
for r in res['signs']: print(r)
for k, v in res['zones'].items(): print(k, v)
print(json.dumps(res['notes'])); print(json.dumps(res['rows'])); print(res['row_pitch_mm']); print(res['fibres'])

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
it = [('Reader V3, mean of 4 passes (map of the image)', gray(cons)), ('Reader V3, single pass', gray(maps['rv3_o+00_reverse'])), ('CONTROL: reversed depth order', gray(maps['rv3_o+00_forward'])),
      ('CONTROL: planes in random order', gray(maps['rv3_o+00_reverse_shuffle']))]
for lab, t in [('tube384 (other model)', 'tube_o+00_reverse'), ('u3d256 (other model)', 'u3d_o+00_reverse'), ('TRACE (other model)', 'trace_o+00_reverse'), ('CONTROL: mean of 4 reversed-order passes', 'cons_FORWARD'), ('Reader V3, minimum over 5 depths', 'min5')]:
    if t in maps: it.append((lab, gray(maps[t])))
sheet(it, 3, B + 'evidence/%s_readers_and_controls_same_window_same_tone.png' % NAME)
sheet([('This mesh (%s)' % NAME, gray(cons)), ('X3 (fable0358_flanc2) at the same 3D points', gray(np.nan_to_num(t3, nan=0.2))), ('WL (fable0358_avantbeta) at the same 3D points', gray(np.nan_to_num(tl, nan=0.2))), ('X1 (fable0358_flanc) at the same 3D points', gray(np.nan_to_num(tx, nan=0.2)))], 2,
      B + 'evidence/%s_vs_X3_X1_WL_same_3D_points.png' % NAME)
dev = np.maximum(np.abs(c8['lx'] - 1), np.abs(c8['ly'] - 1)); dev[~c8['valid']] = np.nan
big = np.kron(np.nan_to_num(dev, nan=-1), np.ones((8, 8), np.float32))[:H, :W]; big = np.pad(big, ((0, H - big.shape[0]), (0, W - big.shape[1])), constant_values=-1)
rgb = np.full((H, W, 3), 255, np.uint8); k = np.clip(big / 0.2, 0, 1)
rgb[..., 0] = (255 * np.clip(2 * k, 0, 1)).astype(np.uint8) * (big >= 0) + 255 * (big < 0); rgb[..., 1] = (255 * np.clip(2 - 2 * k, 0, 1) * 0.85).astype(np.uint8) * (big >= 0) + 255 * (big < 0); rgb[..., 2] = 60 * (big >= 0) + 255 * (big < 0)
rgb[big < 0] = (206, 214, 226); ink = cons > 0.5; rgb[(ndi.binary_dilation(ink, iterations=3) & ~ink) & valid] = (0, 0, 0)
sup_edge = (~support & valid); rgb[sup_edge] = (0.75 * rgb[sup_edge] + 0.25 * np.array([90, 90, 255])).astype(np.uint8)
pb = (ndi.binary_dilation(src == 2, iterations=3) & ndi.binary_dilation(src == 1, iterations=3)) | (ndi.binary_dilation(src == 3, iterations=2) & ~(src == 3)); rgb[pb & valid] = (150, 0, 200)
with_zone(rgb[y0:y1, x0:x1], 'Largest |stretch - 1| per 75-um cell: green 0 %, yellow 10 %, red >= 20 %. Bluish: interface interpolated. Black: outline of the marks. Purple: limit W5 / hinge strip / flank.', sc=0.6).save(B + 'evidence/%s_zone_distortion_map.png' % NAME)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7.5, 3.4))
for lab, col in [('area, W5 part', '#2a6fb0'), ('area, flank part', '#c85f00')]:
    if lab in hist: ax.plot(c, hist[lab] / hist[lab].max(), color=col, lw=1.5, label='%s (peak %.1f deg)' % (lab, fib[lab]['horizontal_family_peak_deg']))
ax.axvline(0, color='#555555', lw=1, ls='--'); ax.set_xlabel('direction of CT lines in the mesh chart (degrees; 0 = along the rows of writing)'); ax.set_ylabel('coherence-weighted share (max = 1)'); ax.set_xlim(-90, 90); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title('Fibre directions of the CT in the area, on each limb of the fold', fontsize=9); fig.tight_layout(); fig.savefig(B + 'evidence/%s_fibre_directions_vs_rows.png' % NAME, dpi=150)
print('FIGURES_DONE')
