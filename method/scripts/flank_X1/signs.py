"""signs.py NAME [thr=0.5] [min_area_px=1200] : table of the marks of the joined surface (connected components of the Reader V3 consensus above thr).
Per mark: box, size, the four readers, the two procedure controls, texture classifier (and its shifted-label control) inside / in a 40-px ring, share of
measured interface, source patch, W5 coordinates, native XYZ. Writes private/signs_NAME.json and a numbered private index image."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageFont
N = sys.argv[1]; thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5; MINA = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
L = lambda t: np.nan_to_num(np.load('maps/%s_%s.npz' % (N, t))['array'].astype(np.float32)); a = L('cons_rv3tta')
maps = {k: L(t) for k, t in [('tube', 'tube_o+00_reverse'), ('u3d', 'u3d_o+00_reverse'), ('trace', 'trace_o+00_reverse'), ('fwd', 'rv3_o+00_forward'), ('shuffle', 'rv3_o+00_reverse_shuffle')] if os.path.exists('maps/%s_%s.npz' % (N, t))}
for k, p in [('tex', 'keep/%s_tex61.npy' % N), ('texctl', 'keep/%s_tex61ctl.npy' % N)]:
    if os.path.exists(p): maps[k] = np.nan_to_num(np.load(p).astype(np.float32))
g = np.load('keep/%s_geom.npz' % N); Q = g['Q']; S = g['support']; lb = np.load('keep/%s_labels.npz' % N); src = lb['src']; x5 = lb['x5']; y5 = lb['y5']
lab, n = ndi.label(a > thr); sl = ndi.find_objects(lab); rows = []
for i, s in enumerate(sl, 1):
    m = lab[s] == i; area = int(m.sum())
    if area < MINA: continue
    y0, y1, x0, x1 = s[0].start, s[0].stop, s[1].start, s[1].stop; pad = 40; s2 = (slice(max(0, y0 - pad), y1 + pad), slice(max(0, x0 - pad), x1 + pad)); m2 = lab[s2] == i
    ring = ndi.binary_dilation(m2, iterations=40) & ~ndi.binary_dilation(m2, iterations=8) & (lab[s2] == 0)
    r = dict(box=[y0, y1, x0, x1], h_mm=round((y1 - y0) * 9.362e-3, 1), w_mm=round((x1 - x0) * 9.362e-3, 1), mm2=round(area * 9.362e-3 ** 2, 2), rv3=round(float(a[s][m].mean()), 2), measured=round(float(S[s][m].mean()), 2),
             src={0: '?', 1: 'W5', 2: 'flanc', 3: 'charniere'}[int(np.bincount(src[s][m]).argmax())], xyz=[int(round(float(v))) for v in Q[:, (y0 + y1) // 2, (x0 + x1) // 2][::-1]])
    for k, v in maps.items():
        r[k] = round(float(v[s][m].mean()), 2)
        if k in ('tex', 'texctl'): r[k + '_ring'] = round(float(v[s2][ring].mean()), 2) if ring.any() else None
    xx = x5[s][m]; yy = y5[s][m]; r['x5'] = int(np.nanmedian(xx)) if np.isfinite(xx).any() else None; r['y5'] = int(np.nanmedian(yy)) if np.isfinite(yy).any() else None
    rows.append(r)
rows.sort(key=lambda r: (round((r['box'][0] + r['box'][1]) / 2 / 330), r['box'][2]))
for k, r in enumerate(rows): r['n'] = k + 1; print(r)
os.makedirs('private', exist_ok=True); json.dump(rows, open('private/signs_%s.json' % N, 'w'), indent=1)
t = (255 * (1 - np.clip((a - .2) / .5, 0, 1))).astype(np.uint8); im = Image.fromarray(np.stack([t] * 3, -1)[::2, ::2]); d = ImageDraw.Draw(im); f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
for r in rows:
    y0, y1, x0, x1 = [v // 2 for v in r['box']]; d.rectangle([x0, y0, x1, y1], outline=(220, 0, 0)); d.text((x0, y0 - 24), str(r['n']), fill=(220, 0, 0), font=f)
im.save('private/signs_%s_INDEX_PRIVATE.png' % N); print(len(rows), 'marks')
