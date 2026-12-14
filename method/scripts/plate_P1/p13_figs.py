"""p13_figs.py TAG VARIANT : evidence figures (annotated, French) and plates for the readers of Greek (no stroke drawn, restored or completed) of the chart TAG;
VARIANT = second chart of the same surface shown as a stability test. Output in /dev/shm/.../final/{evidence,planches}."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
T, T2 = sys.argv[1], sys.argv[2]; D = '/dev/shm/pommeret_fable0358_plaque/'; F = D + 'final/'; PO = '/workdir/pommeret/ink0306/prix_out/'
for d in ('evidence', 'planches'): os.makedirs(F + d, exist_ok=True)
try: FT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 17); FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
except Exception: FT = FB = ImageFont.load_default()
def Lm(tag, t): return np.load(D + 'maps/%s_%s.npz' % (tag, t))['array'].astype(np.float32)
def tone(m, v=None, lo=0.2, hi=0.7):
    im = np.clip((np.nan_to_num(m, nan=lo) - lo) / (hi - lo), 0, 1); rgb = np.repeat((255 - im * 255).astype(np.uint8)[:, :, None], 3, 2)
    if v is not None: rgb[~v] = (205, 210, 225)
    return rgb
def rs(a, z): return np.asarray(Image.fromarray(a).resize((max(1, int(round(a.shape[1] * z))), max(1, int(round(a.shape[0] * z)))), Image.LANCZOS))
def panel(a, title, z=1.0, bar_mm=2.0):
    a = rs(a, z); h = 26; cv = Image.new('RGB', (a.shape[1], a.shape[0] + h + 20), (255, 255, 255)); cv.paste(Image.fromarray(a), (0, h)); d = ImageDraw.Draw(cv); d.text((4, 3), title, fill=(0, 0, 0), font=FT)
    bp = int(round(bar_mm / 9.362e-3 * z)); d.rectangle([6, a.shape[0] + h + 6, 6 + bp, a.shape[0] + h + 11], fill=(0, 0, 0)); d.text((14 + bp, a.shape[0] + h + 1), '%g mm' % bar_mm, fill=(0, 0, 0), font=FT); return np.asarray(cv)
def grid(ps, ncol, title=None):
    w = max(p.shape[1] for p in ps); h = max(p.shape[0] for p in ps); rows = []
    for r in range(0, len(ps), ncol):
        row = [np.pad(p, ((0, h - p.shape[0]), (0, w - p.shape[1]), (0, 0)), constant_values=255) for p in ps[r:r + ncol]]
        while len(row) < ncol: row.append(np.full((h, w, 3), 255, np.uint8))
        rows.append(np.concatenate([np.concatenate([q, np.full((h, 8, 3), 255, np.uint8)], 1) for q in row], 1))
    img = np.concatenate(rows, 0)
    if title:
        cv = Image.new('RGB', (img.shape[1], img.shape[0] + 34), (255, 255, 255)); cv.paste(Image.fromarray(img), (0, 34)); ImageDraw.Draw(cv).text((6, 5), title, fill=(0, 0, 0), font=FB); img = np.asarray(cv)
    return img
def load(tag):
    g = np.load(D + '%s_geom.npz' % tag); a = np.load(D + '%s_aux.npz' % tag); c = np.load(D + 'keep/%s_chart.npz' % tag); st = np.load(D + '%s_stack.npy' % tag, mmap_mode='r')
    return dict(val=g['valid'], sup=g['support'], gap=a['gap'], x3=a['x3cons'], ss=c['ss'], cc=c['cc'], lab=c['lab'], st=st, hole=np.load(D + '%s_holemask.npy' % tag))
def box_from(G, cs_box, pad=0):
    c0, c1, s0, s1 = cs_box; m = G['val'] & (G['cc'] >= c0) & (G['cc'] <= c1) & (G['ss'] >= s0) & (G['ss'] <= s1); ys, xs = np.nonzero(m); return [max(ys.min() - pad, 0), ys.max() + pad, max(xs.min() - pad, 0), xs.max() + pad]
G = load(T); G2 = load(T2); marks = json.load(open(D + '%s_marks.json' % T))
def find(Gx, tag, c_, s_):
    mk = json.load(open(D + '%s_marks.json' % tag)); best = min(mk, key=lambda r: (r['c'] - c_) ** 2 + (r['s'] - s_) ** 2); return best
s7 = find(G, T, 12, -533); s6 = find(G, T, 300, 400); print('sign 7', s7['x'], s7['y'], 'sign 6', s6['x'], s6['y'])
# window of row 3 from the flank sign to the dotted upright, with margin; and a larger window with the hole
y0 = min(s7['y'][0], s6['y'][0]) - 150; y1 = max(s7['y'][1], s6['y'][1]) + 110; x0 = s6['x'][0] - 110; x1 = s7['x'][1] + 110; R3 = [max(y0, 0), min(y1, G['val'].shape[0]), max(x0, 0), min(x1, G['val'].shape[1])]
hy, hx = np.nonzero(G['hole']); BW = [max(min(hy.min(), R3[0]) - 60, 0), min(max(hy.max(), R3[1]) + 40, G['val'].shape[0]), R3[2], R3[3]]
json.dump(dict(tag=T, row3_window_y0_y1_x0_x1=[int(v) for v in R3], hole_window_y0_y1_x0_x1=[int(v) for v in BW], sign7=s7, sign6=s6), open(D + '%s_windows.json' % T, 'w'), indent=1)
def crop(a, w): return a[w[0]:w[1], w[2]:w[3]]
def ctim(Gx, w): return np.repeat(np.clip((np.asarray(Gx['st'][13:15, w[0]:w[1], w[2]:w[3]]).mean(0) - 40) / 160 * 255, 0, 255).astype(np.uint8)[:, :, None], 3, 2)
def expo(Gx, w):
    v = crop(Gx['val'], w); sp = crop(Gx['sup'], w); gp = crop(Gx['gap'], w); E = np.full(v.shape + (3,), 255, np.uint8); E[v & sp & (gp < 3)] = (240, 150, 60); E[v & sp & (gp < 1.5)] = (200, 40, 40); E[v & ~sp] = (110, 160, 220); E[~v] = (205, 210, 225); return E
# --- evidence 1: readers and controls, same window, same tone
v = crop(G['val'], BW); z = 0.62
ps = [panel(tone(crop(Lm(T, t), BW), v), n, z) for n, t in [('Reader V3, consensus (4 passes)', 'cons_rv3tta'), ('Reader V3, passe simple', 'rv3_o+00_reverse'), ('Reader V3, minimum sur 5 profondeurs (-4..+4)', 'min5_rv3'), ('tube384', 'tube_o+00_reverse'), ('u3d256', 'u3d_o+00_reverse'), ('TRACE', 'trace_o+00_reverse'), ('moyenne géométrique des 4 modèles', 'geo4'),
      ('TÉMOIN : Reader V3, ordre des plans inversé (4 passes)', 'cons_rv3tta_FORWARD'), ('TÉMOIN : Reader V3, plans mélangés', 'rv3_o+00_reverse_shuffle'), ('TÉMOIN : tube384, ordre inversé', 'tube_o+00_forward'), ('TÉMOIN : u3d256, ordre inversé', 'u3d_o+00_forward'), ('TÉMOIN : TRACE, ordre inversé', 'trace_o+00_forward')]]
x3 = crop(G['x3'], BW); ps += [panel(tone(x3, np.isfinite(x3)), 'surface X3 aux mêmes points 3D (gris-bleu : hors du maillage X3 = la plaque retirée)', z), panel(ctim(G, BW), 'CT 1 à 2 voxels sous la face (aucun modèle)', z), panel(expo(G, BW), 'blanc : lame d\'air >= 3 voxels ; orange : 2 ; rouge : <= 1 ; bleu : interface non mesurée', z)]
Image.fromarray(grid(ps, 3, 'PHerc0358, site B : le pli entre la haste à point (à droite) et le signe du flanc (à gauche), morceau aplani à part (%s). Blanc = 0,20 ; noir = 0,70. Aucun trait dessiné.' % T)).save(F + 'evidence/PHerc0358_siteB_plaque_%s_lecteurs_et_temoins_meme_fenetre_meme_ton.png' % T)
# --- evidence 2: stability, the two charts side by side (row 3 window of each)
def r3win(Gx, tag):
    a = find(Gx, tag, 12, -533); b = find(Gx, tag, 300, 400); return [max(min(a['y'][0], b['y'][0]) - 150, 0), min(max(a['y'][1], b['y'][1]) + 110, Gx['val'].shape[0]), max(b['x'][0] - 110, 0), min(a['x'][1] + 110, Gx['val'].shape[1])]
W2 = r3win(G2, T2); ps = []
for Gx, tag, w in [(G, T, R3), (G2, T2, W2)]:
    vv = crop(Gx['val'], w)
    ps += [panel(tone(crop(Lm(tag, 'cons_rv3tta'), w), vv), '%s : Reader V3, consensus' % tag, 0.8), panel(tone(crop(Lm(tag, 'u3d_o+00_reverse'), w), vv), '%s : u3d256' % tag, 0.8), panel(tone(crop(Lm(tag, 'cons_rv3tta_FORWARD'), w), vv), '%s : TÉMOIN ordre inversé (4 passes)' % tag, 0.8), panel(tone(crop(Lm(tag, 'rv3_o+00_reverse_shuffle'), w), vv), '%s : TÉMOIN plans mélangés' % tag, 0.8)]
Image.fromarray(grid(ps, 4, 'Rangée 3 du signe du flanc à la haste à point, sur deux aplanissements du même morceau (%s et %s). Aucun trait dessiné.' % (T, T2))).save(F + 'evidence/PHerc0358_siteB_plaque_rangee3_deux_aplanissements_%s_%s.png' % (T, T2))
# --- evidence 3: the chart, CT with the fold, sources, exposure
full = [0, G['val'].shape[0], 0, G['val'].shape[1]]; ct = ctim(G, full); fl = (np.abs(G['ss']) < 2.5) & G['val']; ctl = ct.copy(); ctl[ndi.binary_dilation(fl, iterations=1)] = (255, 60, 60)
src = np.zeros(ct.shape, np.uint8)
for k, col in {0: (90, 90, 90), 1: (255, 150, 30), 2: (140, 85, 20), 3: (70, 200, 70), 4: (230, 230, 70)}.items(): src[G['lab'] == k] = col
hb = ndi.binary_dilation(G['hole'], iterations=3) & ~G['hole']; src[hb] = (0, 0, 0)
ps = [panel(ct, 'CT 1 à 2 voxels sous la face, morceau aplani à part : les fibres passent droit à travers le pli', 0.6, 5), panel(ctl, 'le même, ligne de pli en rouge (pied de la branche montante)', 0.6, 5), panel(src, 'origine : orange = branche basse mesurée (brun : non mesurée) ; vert = flanc à l\'air ; jaune = flanc sous joint ; gris = interpolé ; contour noir = ancien trou de X3', 0.6, 5), panel(expo(G, full), 'après recalage : blanc = lame d\'air >= 3 voxels ; orange 2 ; rouge <= 1 ; bleu = non mesuré', 0.6, 5)]
Image.fromarray(grid(ps, 2, 'PHerc0358, site B : le morceau de feuille suivi à travers le pli (%s), aplani seul, sans condition sur les fibres ni sur l\'encre.' % T)).save(F + 'evidence/PHerc0358_siteB_plaque_%s_morceau_CT_pli_sources_exposition.png' % T)
# --- plates for the readers of Greek: no annotation at all on the image body
def plate(a, name, z, bar_mm=5.0, cap=''):
    a = rs(a, z); pad = 24; cv = Image.new('RGB', (a.shape[1] + 2 * pad, a.shape[0] + 2 * pad + 44), (255, 255, 255)); cv.paste(Image.fromarray(a), (pad, pad)); d = ImageDraw.Draw(cv); bp = int(round(bar_mm / 9.362e-3 * z)); yb = a.shape[0] + 2 * pad + 8
    d.rectangle([pad, yb, pad + bp, yb + 6], fill=(0, 0, 0)); d.text((pad + bp + 12, yb - 8), '%g mm   %s' % (bar_mm, cap), fill=(0, 0, 0), font=FT); cv.save(F + 'planches/' + name)
c = Lm(T, 'cons_rv3tta')
plate(tone(crop(c, R3), crop(G['val'], R3)), 'PHerc0358_siteB_plaque_%s_rangee3_du_signe_du_flanc_a_la_haste_a_point_sans_annotation_x2.png' % T, 2.0, 2.0, 'Reader V3, consensus ; blanc 0,20, noir 0,70 ; aucun trait dessiné')
plate(tone(crop(c, R3), crop(G['val'], R3), 0.3, 0.6), 'PHerc0358_siteB_plaque_%s_rangee3_ton_raide_sans_annotation_x2.png' % T, 2.0, 2.0, 'Reader V3, consensus ; blanc 0,30, noir 0,60 ; aucun trait dessiné')
plate(tone(crop(Lm(T, 'geo4'), R3), crop(G['val'], R3), 0.15, 0.6), 'PHerc0358_siteB_plaque_%s_rangee3_quatre_modeles_sans_annotation_x2.png' % T, 2.0, 2.0, 'moyenne géométrique de quatre lecteurs ; blanc 0,15, noir 0,60 ; aucun trait dessiné')
plate(ctim(G, R3), 'PHerc0358_siteB_plaque_%s_rangee3_CT_sous_la_face_x2.png' % T, 2.0, 2.0, 'CT 1 à 2 voxels sous la face, aucun modèle')
plate(tone(c, G['val']), 'PHerc0358_siteB_plaque_%s_morceau_entier_sans_annotation.png' % T, 1.0, 5.0, 'Reader V3, consensus ; blanc 0,20, noir 0,70 ; aucun trait dessiné')
x3 = G['x3']; top = tone(crop(x3, BW), np.isfinite(crop(x3, BW))); bot = tone(crop(c, BW), crop(G['val'], BW)); plate(np.concatenate([top, np.full((14, top.shape[1], 3), 255, np.uint8), bot], 0), 'PHerc0358_siteB_plaque_%s_avant_apres_X3_troue_en_haut_morceau_suivi_en_bas_sans_annotation.png' % T, 1.2, 5.0, 'en haut : X3 aux mêmes points (gris-bleu = plaque retirée) ; en bas : le morceau suivi ; aucun trait dessiné')
c2 = Lm(T2, 'cons_rv3tta'); plate(tone(crop(c2, W2), crop(G2['val'], W2)), 'PHerc0358_siteB_plaque_%s_rangee3_second_aplanissement_sans_annotation_x2.png' % T2, 2.0, 2.0, 'second aplanissement du même morceau ; Reader V3, consensus ; aucun trait dessiné')
print('figures written', sorted(os.listdir(F + 'evidence')), sorted(os.listdir(F + 'planches')))
