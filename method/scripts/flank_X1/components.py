import sys, json, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageFont
M = '/workdir/pommeret/ink0306/prix_out/fable0358_flanc/maps/'; B = '/workdir/pommeret/ink0306/prix_out/fable0358_flanc/'
tag = sys.argv[1]; thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5; MINA = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
a = np.nan_to_num(np.load(f'{M}{tag}_cons_rv3tta.npz')['array'].astype(np.float32))
oth = {m: np.nan_to_num(np.load(f'{M}{tag}_{m}_o+00_reverse.npz')['array'].astype(np.float32)) for m in ('tube', 'u3d', 'trace')}
fwd = np.nan_to_num(np.load(f'{M}{tag}_rv3_o+00_forward.npz')['array'].astype(np.float32)); shf = np.nan_to_num(np.load(f'{M}{tag}_rv3_o+00_reverse_shuffle.npz')['array'].astype(np.float32))
g = np.load(f'{B}keep/{tag}_geom.npz'); Qg = g['Q']; S = ndi.binary_closing(g['support'], iterations=3)
lab, n = ndi.label(a > thr); sl = ndi.find_objects(lab); rows = []
for i, s in enumerate(sl, 1):
    m = lab[s] == i; area = int(m.sum())
    if area < MINA: continue
    y0, y1, x0, x1 = s[0].start, s[0].stop, s[1].start, s[1].stop
    rows.append(dict(id=i, box=[y0, y1, x0, x1], h_mm=round((y1 - y0) * 9.362e-3, 2), w_mm=round((x1 - x0) * 9.362e-3, 2), area_mm2=round(area * 9.362e-3 ** 2, 3), peak=round(float(a[s][m].max()), 2),
                     mean_rv3=round(float(a[s][m].mean()), 2), xyz=[int(round(float(v))) for v in Qg[:, (y0 + y1) // 2, (x0 + x1) // 2][::-1]], **{k: round(float(v[s][m].mean()), 2) for k, v in oth.items()}, fwd=round(float(fwd[s][m].mean()), 2), shuffle=round(float(shf[s][m].mean()), 2), on_support=round(float(S[s][m].mean()), 2)))
rows.sort(key=lambda r: (round(r['box'][0] / 500), r['box'][2]))
for k, r in enumerate(rows): r['n'] = k + 1; print(r)
json.dump(rows, open(B + f'private/components_{tag}.json', 'w'), indent=1)
t = (255 * (1 - np.clip((a - .2) / .5, 0, 1))).astype(np.uint8); im = Image.fromarray(np.stack([t] * 3, -1)[::2, ::2]); d = ImageDraw.Draw(im); f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
for r in rows:
    y0, y1, x0, x1 = [v // 2 for v in r['box']]; d.rectangle([x0, y0, x1, y1], outline=(220, 0, 0)); d.text((x0, y0 - 24), str(r['n']), fill=(220, 0, 0), font=f)
im.save(B + f'private/components_{tag}_INDEX_PRIVATE.png')
