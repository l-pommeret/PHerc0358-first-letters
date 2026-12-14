"""neutral3.py SPEC.json : neutral review set (no titles, no roles, no annotation; 1 cm bar) + private manifest kept apart.
Item fields: source (.npz key 'array' or given key, or .npy), kind 'map' (dark = strong response) or 'ct' (grey levels as is), lo, hi,
mask (.npy bool; outside = uniform grey), valid_from/valid_key, crop [y0,y1,x0,x1], rot90, um, sigma (gaussian inside mask), role, label."""
import sys, os, json, hashlib, numpy as np, cv2
sys.dont_write_bytecode = True
from PIL import Image, ImageDraw, ImageFont
B = '/workdir/pommeret/ink0306/prix_out/fable0358_3/'; UM = 9.362
spec = json.load(open(sys.argv[1])); rng = np.random.default_rng(spec.get('seed', 35803)); items = spec['items']
order = rng.permutation(len(items)); os.makedirs(B + 'neutral', exist_ok=True); os.makedirs(B + 'private', exist_ok=True)
for f in os.listdir(B + 'neutral'):
    if f.endswith('.png'): os.remove(B + 'neutral/' + f)
def arr(path, key='array'):
    return np.load(path)[key].astype(np.float32) if path.endswith('.npz') else np.load(path).astype(np.float32)
def load(it):
    if 'mean_of' in it: a = np.nanmean(np.stack([arr(f) for f in it['mean_of']]), 0)
    elif 'geomean_of' in it: a = np.exp(np.mean(np.stack([np.log(np.clip(np.nan_to_num(arr(f)), 1e-3, 1)) for f in it['geomean_of']]), 0))
    else: a = arr(it['source'], it.get('key', 'array')) / it.get('divisor', 1.0)
    if 'plane' in it: a = a[it['plane']]
    v = np.isfinite(a)
    if 'valid_from' in it: v = np.load(it['valid_from'])[it.get('valid_key', 'valid')].astype(bool)
    if 'mask' in it: v = v & np.load(it['mask']).astype(bool)
    if it.get('kind') == 'ct' and 'mask' not in it and 'valid_from' not in it: v = a > 0
    a = np.nan_to_num(a)
    if it.get('sigma', 0) > 0:
        s = it['sigma']; w = cv2.GaussianBlur(v.astype(np.float32), (0, 0), s); a = cv2.GaussianBlur(np.where(v, a, 0).astype(np.float32), (0, 0), s) / np.maximum(w, 1e-4)
    if 'crop' in it: y0, y1, x0, x1 = it['crop']; a = a[y0:y1, x0:x1]; v = v[y0:y1, x0:x1]
    k = it.get('rot90', 0)
    if k: a = np.rot90(a, k); v = np.rot90(v, k)
    ys, xs = np.nonzero(v); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return a[y0:y1, x0:x1], v[y0:y1, x0:x1], [int(y0), int(y1), int(x0), int(x1)]
manifest = {}
try: font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 26)
except Exception: font = ImageFont.load_default()
for nidx, idx in enumerate(order):
    it = items[idx]; a, v, bbox = load(it); lo, hi = it.get('lo', 0.2), it.get('hi', 0.7)
    q = np.clip((a - lo) / (hi - lo), 0, 1); t = (255 * (q if it.get('kind') == 'ct' else 1 - q)).astype(np.uint8); t[~v] = 205
    um = it.get('um', UM); bar = int(round(10000 / um)); pad = 30
    Wc = max(t.shape[1] + 2 * pad, bar + 2 * pad + 120); canvas = np.full((t.shape[0] + 2 * pad + 70, Wc), 255, np.uint8); canvas[pad:pad + t.shape[0], pad:pad + t.shape[1]] = t
    im = Image.fromarray(canvas); d = ImageDraw.Draw(im); yb = t.shape[0] + 2 * pad + 18
    d.rectangle([pad, yb, pad + bar, yb + 7], fill=0); d.text((pad + bar + 14, yb - 12), '1 cm', fill=0, font=font)
    name = f"{spec.get('prefix', 'n')}{nidx + 1:02d}.png"; im.save(B + 'neutral/' + name)
    rec = dict(it); rec.update(image=name, bbox_after_crop_rot=bbox, body_origin=[pad, pad], bar_px=bar, um_per_px=um, tone_lo=lo, tone_hi=hi, sha256=hashlib.sha256(open(B + 'neutral/' + name, 'rb').read()).hexdigest(), size=list(im.size))
    manifest[name] = rec
json.dump(manifest, open(B + 'private/neutral_manifest_PRIVATE.json', 'w'), indent=1)
with open(B + 'private/neutral_correspondance_PRIVATE.txt', 'w') as f:
    for k in sorted(manifest): f.write(f"{k}\t{manifest[k]['role']}\t{manifest[k].get('label', '')}\n")
open(B + 'neutral/LISEZ_MOI.txt', 'w').write(
    "Images en niveaux de gris, une par fichier ; gris uniforme = hors surface. Deux sortes d'images sont mélangées :\n"
    "des cartes (sombre = réponse forte de la carte) et des vues de tomographie (clair = matière dense).\n"
    "La barre noire sous chaque image mesure 1 cm à l'échelle de l'image. Les images sont indépendantes ; certaines peuvent se répéter\n"
    "ou montrer la même zone autrement ; l'orientation n'est pas garantie. Aucune annotation n'a été ajoutée.\n")
print('wrote', len(manifest), 'images')
