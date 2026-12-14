"""p14_neutral.py MAIN VARIANT : neutral review set of study fable0358_plaque (no title, no role, no annotation; 1 cm bar), candidates mixed with procedure
controls on the same windows / tone, a no-model control, and the usual external controls. Private correspondence kept apart in final/private."""
import sys, os, json, hashlib, numpy as np
sys.dont_write_bytecode = True
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
T, T2 = sys.argv[1], sys.argv[2]; D = '/dev/shm/pommeret_fable0358_plaque/'; F = D + 'final/'; M = D + 'maps/'; PO = '/workdir/pommeret/ink0306/prix_out/'; UM = 9.362
os.makedirs(F + 'neutral', exist_ok=True); os.makedirs(F + 'private', exist_ok=True); os.makedirs(M + 'derived', exist_ok=True)
Wn = json.load(open(D + '%s_windows.json' % T)); R3 = Wn['row3_window_y0_y1_x0_x1']; BW = Wn['hole_window_y0_y1_x0_x1']
# derived maps: X3 at the same 3D points, CT under the surface, validity ; second chart row-3 window
def derive(tag):
    g = np.load(D + '%s_geom.npz' % tag); a = np.load(D + '%s_aux.npz' % tag); v = g['valid']; st = np.load(D + '%s_stack.npy' % tag, mmap_mode='r')
    ct = (np.asarray(st[13], np.float32) + np.asarray(st[14], np.float32)) / 2; lo, hi = np.percentile(ct[v], [1.0, 99.5]); c = np.clip((ct - lo) / max(hi - lo, 1e-3), 0, 1); c[~v] = np.nan
    np.savez_compressed(M + 'derived/%s_CT_under_surface.npz' % tag, array=c.astype(np.float16)); np.savez_compressed(M + 'derived/%s_X3_same_points.npz' % tag, array=a['x3cons'].astype(np.float16)); np.savez_compressed(M + 'derived/%s_valid.npz' % tag, valid=v)
derive(T); derive(T2)
mk2 = json.load(open(D + '%s_marks.json' % T2)); nearest = lambda c_, s_: min(mk2, key=lambda r: (r['c'] - c_) ** 2 + (r['s'] - s_) ** 2); a7 = nearest(12, -533); a6 = nearest(300, 400); v2 = np.load(M + 'derived/%s_valid.npz' % T2)['valid']
R3b = [max(min(a7['y'][0], a6['y'][0]) - 150, 0), min(max(a7['y'][1], a6['y'][1]) + 110, v2.shape[0]), max(a6['x'][0] - 110, 0), min(a7['x'][1] + 110, v2.shape[1])]
items = []
def add(role, label, src, **kw):
    if not os.path.exists(src): print('MISSING', src); return
    items.append(dict(role=role, label=label, source=src, **kw))
V = dict(valid_from=M + 'derived/%s_valid.npz' % T); V2 = dict(valid_from=M + 'derived/%s_valid.npz' % T2); m = lambda t, tag=T: M + '%s_%s.npz' % (tag, t)
d = '%s = the piece of the sheet followed through the fold (lower limb with the dotted upright, fold line, flank with its sign of row 3), flattened on its own; the former hole of the X3 mesh is inside' % T
add('candidate', 'rv3 consensus (o0,-2,+2,r90), row 3 from the flank sign to the dotted upright, zoom x2: ' + d, m('cons_rv3tta'), crop=R3, zoom=2.0, **V)
add('candidate', 'rv3 consensus, window of the former hole (interline 2-3 and row 3), zoom x1.3', m('cons_rv3tta'), crop=BW, zoom=1.3, **V)
add('candidate', 'rv3 consensus, whole piece', m('cons_rv3tta'), **V)
add('candidate', 'rv3 single pass, row 3 window x2', m('rv3_o+00_reverse'), crop=R3, zoom=2.0, **V)
add('candidate_strict', 'rv3 MIN over 5 depths (-4..+4), row 3 window x2', m('min5_rv3'), crop=R3, zoom=2.0, **V)
add('candidate', 'u3d256, row 3 window x2', m('u3d_o+00_reverse'), crop=R3, zoom=2.0, **V)
add('candidate', 'TRACE, row 3 window x2', m('trace_o+00_reverse'), crop=R3, zoom=2.0, **V)
add('candidate', 'tube384, row 3 window x2', m('tube_o+00_reverse'), crop=R3, zoom=2.0, **V)
add('candidate', 'geometric mean of 4 models, row 3 window x2', m('geo4'), crop=R3, zoom=2.0, lo=0.15, hi=0.6, **V)
add('candidate_tone', 'rv3 consensus, row 3 window x2, steeper tone 0.30-0.60', m('cons_rv3tta'), crop=R3, zoom=2.0, lo=0.30, hi=0.60, **V)
add('candidate', 'rv3 consensus, row 3 window x2, displayed rotated by 90 degrees', m('cons_rv3tta'), crop=R3, zoom=2.0, rot90=1, **V)
add('candidate_variant_chart', '%s (second flattening of the same piece, turned by 3 degrees) rv3 consensus, row 3 window x2' % T2, m('cons_rv3tta', T2), crop=R3b, zoom=2.0, **V2)
add('candidate_variant_chart', '%s u3d256, row 3 window x2' % T2, m('u3d_o+00_reverse', T2), crop=R3b, zoom=2.0, **V2)
add('previous_surface', 'X3 final mesh (fable0358_flanc2) rv3 consensus at the same 3D points, row 3 window x2 (uniform grey = removed plate)', M + 'derived/%s_X3_same_points.npz' % T, crop=R3, zoom=2.0)
add('previous_surface', 'X3 final mesh at the same 3D points, window of the former hole x1.3', M + 'derived/%s_X3_same_points.npz' % T, crop=BW, zoom=1.3)
add('negative_procedure', 'rv3 FORWARD (reversed depth order), consensus of 4 passes, row 3 window x2', m('cons_rv3tta_FORWARD'), crop=R3, zoom=2.0, **V)
add('negative_procedure', 'rv3 planes SHUFFLED, row 3 window x2', m('rv3_o+00_reverse_shuffle'), crop=R3, zoom=2.0, **V)
add('negative_procedure', 'rv3 FORWARD consensus, window of the former hole x1.3', m('cons_rv3tta_FORWARD'), crop=BW, zoom=1.3, **V)
add('negative_procedure', 'rv3 planes SHUFFLED, window of the former hole x1.3', m('rv3_o+00_reverse_shuffle'), crop=BW, zoom=1.3, **V)
add('negative_procedure', 'rv3 FORWARD consensus, whole piece', m('cons_rv3tta_FORWARD'), **V)
add('negative_procedure', 'u3d256 FORWARD, row 3 window x2', m('u3d_o+00_forward'), crop=R3, zoom=2.0, **V)
add('negative_procedure', 'TRACE FORWARD, row 3 window x2', m('trace_o+00_forward'), crop=R3, zoom=2.0, **V)
add('negative_procedure', 'tube384 FORWARD, row 3 window x2', m('tube_o+00_forward'), crop=R3, zoom=2.0, **V)
add('negative_procedure', 'rv3 FORWARD consensus, row 3 window x2, steeper tone 0.30-0.60 (control of the tone variant)', m('cons_rv3tta_FORWARD'), crop=R3, zoom=2.0, lo=0.30, hi=0.60, **V)
add('negative_procedure', 'rv3 FORWARD single pass, row 3 window x2, displayed rotated by 90 degrees', m('rv3_o+00_forward'), crop=R3, zoom=2.0, rot90=1, **V)
add('negative_procedure', '%s rv3 FORWARD consensus, row 3 window x2' % T2, m('cons_rv3tta_FORWARD', T2), crop=R3b, zoom=2.0, **V2)
add('negative_procedure', '%s rv3 planes SHUFFLED, row 3 window x2' % T2, m('rv3_o+00_reverse_shuffle', T2), crop=R3b, zoom=2.0, **V2)
add('negative_procedure', '%s u3d256 FORWARD, row 3 window x2' % T2, m('u3d_o+00_forward', T2), crop=R3b, zoom=2.0, **V2)
add('negative_physical_input', 'CT 1-2 voxels under the surface, no model (dark = dense), row 3 window x2', M + 'derived/%s_CT_under_surface.npz' % T, crop=R3, zoom=2.0, lo=0.1, hi=0.9, **V)
P2 = PO + 'fable0358_2/maps/'
add('negative_procedure', 'NHM face rv3 FORWARD', P2 + 'ctl_nhm_c001_rv3_o+00_forward.npz')
add('negative_anatomical', 'opposite wall of the NHM air pocket (nhm/c000) rv3 reverse', P2 + 'ctl_nhm_c000_rv3_o+00_reverse.npz')
add('negative_anatomical', 'large exposed face a003t11/c001 rv3 reverse (no response in survey)', P2 + 'ctl_a003t11_c001_rv3_o+00_reverse.npz')
add('negative_anatomical', 'large exposed face a004t12/c000 rv3 reverse (no response in survey)', P2 + 'ctl_a004t12_c000_rv3_o+00_reverse.npz')
add('hard_control_mass', 'hz2/c037 mass (passes automatic controls, no letter identity) rv3 reverse', P2 + 'ctl_hz2_c037_rv3_o+00_reverse.npz')
add('positive_known', 'NHM face (nhm/c001) rv3 reverse', P2 + 'ctl_nhm_c001_rv3_o+00_reverse.npz')
add('positive_known', 'NHM face u3d reverse', P2 + 'ctl_nhm_c001_u3d_o+00_reverse.npz')
add('positive_external', 'PHerc0841 known text, Reader V3 map from inkfond_sol', PO + 'inkfond_sol/maps/base_0841_w00.npz', key='prediction', crop=[2176, 3200, 2176, 3712], um=9.366)
add('positive_external', 'PHerc0306B prize line, Reader V3 map from inkfond_sol', PO + 'inkfond_sol/maps/base_0306B_final.npz', key='prediction', crop=[420, 1300, 480, 4720], um=8.64)
add('external_unannotated', 'PHerc0841 zone without annotated ink (probably contains ink; not a true negative)', PO + 'inkfond_sol/maps/base_0841_w00.npz', key='prediction', crop=[384, 1408, 1408, 2944], um=9.366)
spec = dict(seed=358911, prefix='n', items=items); json.dump(spec, open(F + 'private/neutral_spec_PRIVATE.json', 'w'), indent=1); print(len(items), 'items')
rng = np.random.default_rng(spec['seed']); order = rng.permutation(len(items))
def load(it):
    z = np.load(it['source']); a = z[it.get('key', 'array')].astype(np.float32) / it.get('divisor', 1.0)
    v = np.load(it['valid_from'])[it.get('valid_key', 'valid')].astype(bool) if 'valid_from' in it else np.isfinite(a)
    if 'crop' in it: y0, y1, x0, x1 = it['crop']; a = a[y0:y1, x0:x1]; v = v[y0:y1, x0:x1]
    if 'valid_from' in it: v = v & np.isfinite(a) | v
    k = it.get('rot90', 0)
    if k: a = np.rot90(a, k); v = np.rot90(v, k)
    if 'crop' not in it or True:
        ys, xs = np.nonzero(v | np.isfinite(a)); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; a = a[y0:y1, x0:x1]; v = v[y0:y1, x0:x1]
    v = v & np.isfinite(a) if 'valid_from' not in it else v; a = np.nan_to_num(a, nan=it.get('lo', 0.2)); zf = it.get('zoom', 1.0)
    if zf != 1.0: a = ndi.zoom(a, zf, order=1); v = ndi.zoom(v.astype(np.float32), zf, order=1) > 0.5
    return a, v
try: font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 26)
except Exception: font = ImageFont.load_default()
manifest = {}
for n_, idx in enumerate(order):
    it = items[idx]; a, v = load(it); lo, hi = it.get('lo', 0.2), it.get('hi', 0.7); t = (255 * (1 - np.clip((a - lo) / (hi - lo), 0, 1))).astype(np.uint8); t[~v] = 205
    um = it.get('um', UM) / it.get('zoom', 1.0); bar = int(round(10000 / um)); pad = 30; Wc = max(t.shape[1] + 2 * pad, bar + 2 * pad + 110); canvas = np.full((t.shape[0] + 2 * pad + 70, Wc), 255, np.uint8); canvas[pad:pad + t.shape[0], pad:pad + t.shape[1]] = t
    im = Image.fromarray(canvas); dr = ImageDraw.Draw(im); yb = t.shape[0] + 2 * pad + 18; dr.rectangle([pad, yb, pad + bar, yb + 7], fill=0); dr.text((pad + bar + 14, yb - 12), '1 cm', fill=0, font=font)
    name = 'n%02d.png' % (n_ + 1); im.save(F + 'neutral/' + name, optimize=True); rec = dict(it); rec.update(image=name, bar_px=bar, um_per_px=um, tone_white=lo, tone_black=hi, sha256=hashlib.sha256(open(F + 'neutral/' + name, 'rb').read()).hexdigest(), size=list(im.size)); manifest[name] = rec
json.dump(manifest, open(F + 'private/neutral_manifest_PRIVATE.json', 'w'), indent=1)
with open(F + 'private/neutral_correspondance_PRIVATE.txt', 'w') as f:
    for k in sorted(manifest): f.write('%s\t%s\t%s\n' % (k, manifest[k]['role'], manifest[k].get('label', '')))
open(F + 'neutral/LISEZ_MOI.txt', 'w').write("Images en niveaux de gris, une par fichier. Sombre = réponse forte de la carte ; gris uniforme = hors surface.\nLa barre noire sous chaque image mesure 1 cm à l'échelle de l'image. Les images sont indépendantes, certaines peuvent se répéter\nou montrer la même zone autrement ; l'orientation n'est pas garantie. Aucune annotation n'a été ajoutée.\n")
with open(F + 'neutral/SHA256SUMS', 'w') as f:
    for k in sorted(manifest): f.write('%s  %s\n' % (manifest[k]['sha256'], k))
print('wrote', len(manifest), 'images')
