"""neutral.py SPEC.json : build the neutral review set (no titles, no roles; 1 cm bar) + private manifest kept apart."""
import sys, os, json, hashlib, numpy as np
sys.dont_write_bytecode = True
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
B = '/dev/shm/pommeret_fable0358_deroule/'; UM = 9.362
spec = json.load(open(sys.argv[1])); rng = np.random.default_rng(spec.get('seed', 3582)); items = spec['items']
order = rng.permutation(len(items)); os.makedirs(B + 'neutral', exist_ok=True); os.makedirs(B + 'private', exist_ok=True)
def load(it):
    if 'mean_of' in it:
        arrs = [np.load(f)['array'].astype(np.float32) for f in it['mean_of']]; a = np.nanmean(np.stack(arrs), 0)
    else:
        z = np.load(it['source']); a = z[it.get('key', 'array')].astype(np.float32) / it.get('divisor', 1.0)
    if 'valid_from' in it: v = np.load(it['valid_from'])[it.get('valid_key', 'valid')].astype(bool)
    else: v = np.isfinite(a)
    if 'crop' in it: y0, y1, x0, x1 = it['crop']; a = a[y0:y1, x0:x1]; v = v[y0:y1, x0:x1]
    k = it.get('rot90', 0)
    if k: a = np.rot90(a, k); v = np.rot90(v, k)
    # crop to bbox of valid
    ys, xs = np.nonzero(v); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    a = np.nan_to_num(a[y0:y1, x0:x1]); v = v[y0:y1, x0:x1]; zf = it.get('zoom', 1.0)
    if zf != 1.0:
        a = ndi.zoom(a, zf, order=1); v = ndi.zoom(v.astype(np.float32), zf, order=1) > 0.5
    return a, v, [int(y0), int(y1), int(x0), int(x1)]
manifest = {}
try: font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 26)
except Exception: font = ImageFont.load_default()
for n, idx in enumerate(order):
    it = items[idx]; a, v, bbox = load(it); lo, hi = it.get('lo', 0.2), it.get('hi', 0.7)
    t = (255 * (1 - np.clip((a - lo) / (hi - lo), 0, 1))).astype(np.uint8); t[~v] = 205
    um = it.get('um', UM) / it.get('zoom', 1.0); bar = int(round(10000 / um)); pad = 30
    Wc = max(t.shape[1] + 2 * pad, bar + 2 * pad + 110); canvas = np.full((t.shape[0] + 2 * pad + 70, Wc), 255, np.uint8)
    canvas[pad:pad + t.shape[0], pad:pad + t.shape[1]] = t
    im = Image.fromarray(canvas); d = ImageDraw.Draw(im); yb = t.shape[0] + 2 * pad + 18
    d.rectangle([pad, yb, pad + bar, yb + 7], fill=0); d.text((pad + bar + 14, yb - 12), '1 cm', fill=0, font=font)
    name = f"{spec.get('prefix', 'v')}{n + 1:02d}.png"; im = Image.fromarray((np.asarray(im) // 4 * 4 + 2).astype(np.uint8)) if os.environ.get('NEUTRAL_Q64') else im; im.save(B + 'neutral/' + name, optimize=True)   # NEUTRAL_Q64=1: 64 grey levels (smaller files; /people quota)
    rec = dict(it); rec.update(image=name, bbox_after_crop_rot=bbox, body_origin=[pad, pad], bar_px=bar, um_per_px=um, tone_white=lo, tone_black=hi,
               sha256=hashlib.sha256(open(B + 'neutral/' + name, 'rb').read()).hexdigest(), size=list(im.size))
    manifest[name] = rec
json.dump(manifest, open(B + 'private/neutral_manifest_PRIVATE.json', 'w'), indent=1)
with open(B + 'private/neutral_correspondance_PRIVATE.txt', 'w') as f:
    for k in sorted(manifest): f.write(f"{k}\t{manifest[k]['role']}\t{manifest[k].get('label', '')}\n")
open(B + 'neutral/LISEZ_MOI.txt', 'w').write(
    "Images en niveaux de gris, une par fichier. Sombre = réponse forte de la carte ; gris uniforme = hors surface.\n"
    "La barre noire sous chaque image mesure 1 cm à l'échelle de l'image. Les images sont indépendantes, certaines peuvent se répéter\n"
    "ou montrer la même zone autrement ; l'orientation n'est pas garantie. Aucune annotation n'a été ajoutée.\n")
print('wrote', len(manifest), 'images')
