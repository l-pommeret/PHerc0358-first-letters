"""p3_planches_c.py OUTDIR : plates of X5c for the papyrologists, WITHOUT any drawn, restored or completed stroke (legends, scale in the margins only; no title names a letter).  Run in x5c/.
 E  the window of the submission image on X5, X5b and X5c (Reader V3, mean of 4 passes, same tone)
 F  the mark at the left end of row 2, enlarged 2 times: X5 (= X5b there), X5c, strict reading, five depths, three other readers, the stack of the official tool, two controls
 G  left half of row 2 (x 1380-2950), X5 and X5c, enlarged 1.4 times
 H  the whole surface X5c"""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plib import *
out = sys.argv[1]; os.makedirs(out, exist_ok=True); B0 = '/dev/shm/pommeret_fable0358_x5b/'
L = lambda p: np.load(p)['array'].astype(np.float32)
off = L('/dev/shm/pommeret_fable0358_x5/maps/XJ_cons_rv3tta.npz'); xb = L(B0 + 'maps/XK_cons_rv3tta.npz'); new = L('maps/XK_cons_rv3tta.npz'); WIN = json.load(open('/workdir/pommeret/pherc0358-first-letters/soumission/final/PHerc0358_siteB_X5.json'))['window_chart_px_y0_y1_x0_x1']
A, B, C, D = WIN
rows = [[panel(tone(off[A:B, C:D]), 'X5 : fenêtre de l\'image de la soumission (x %d–%d, y %d–%d de la carte)' % (C, D, A, B), 0.6)], [panel(tone(xb[A:B, C:D]), 'X5b : la même fenêtre, même ton', 0.6)], [panel(tone(new[A:B, C:D]), 'X5c : la même fenêtre, même ton', 0.6)]]
M = grid(rows, 'PHerc0358, site B — fenêtre de l\'image de la soumission sur X5, X5b et X5c. Lecteur Reader V3 gelé, moyenne de 4 passes. Ton linéaire 0,20 (blanc) – 0,70 (noir).\nGris uniforme = hors surface. Rien n\'est dessiné, restauré ni complété sur les données.', bar_px=int(round(10000 / UM * 0.6)), bar_label='1 cm')
M.save(os.path.join(out, 'PHerc0358_X5c_E_fenetre_de_la_soumission_X5_X5b_et_X5c_sans_annotation.jpg'), quality=90); print(M.size)
# ---- F : the mark at the left end of row 2 (panels whose map does not exist yet are left out: the GPU was shared)
a, b, c, d = 1340, 1690, 1640, 2140; z = 2.0; W0 = (1300, 1560)
def M13(t):
    f = 'maps/M13_%s.npz' % t
    return L(f)[a - W0[0]:b - W0[0], c - W0[1]:d - W0[1]] if os.path.exists(f) else None
def XKm(t):
    f = 'maps/XK_%s.npz' % t
    return L(f)[a:b, c:d] if os.path.exists(f) else None
def VC(t):
    f = 'maps/VC25_%s.npz' % t
    return L(f)[a - W0[0]:b - W0[0], c - W0[1]:d - W0[1]] if os.path.exists(f) else None
def M13b(t):
    f = 'maps/M13b_%s.npz' % t
    return L(f)[a - W0[0]:b - W0[0], c - W0[1]:d - W0[1]] if os.path.exists(f) else None
strict = np.min(np.stack([np.nan_to_num(M13('rv3_o%+03d_reverse' % o), nan=0) for o in (-4, -2, 0, 2, 4)]), 0); strict[~np.isfinite(M13('rv3_o+00_reverse'))] = np.nan
P_ = lambda img, t: panel(tone(img), t, z, fs=15)
def row(items): return [P_(img, t) for img, t in items if img is not None]
vcs = [VC(t) for t in ('rv3_o+00_reverse', 'rv3_o-02_reverse', 'rv3_o+02_reverse', 'rv3_o+00_reverse_r90')]; vcc = np.nanmean(np.stack(vcs), 0) if all(v is not None for v in vcs) else None
rows = [row([(off[a:b, c:d], 'X5 (image de la soumission ; X5b identique ici)\nmoyenne de 4 passes'), (new[a:b, c:d], 'X5c\nmoyenne de 4 passes'), (strict, 'X5c : lecture stricte\n(minimum de −4 à +4 voxels)'), (vcc, 'X5c : pile rendue par l\'outil officiel\nvc_render_tifxyz, moyenne de 4 passes')]),
        row([(M13('rv3_o%+03d_reverse' % o), 'X5c, lecteur %+d voxels\n(%s)' % (o, 'vers l\'air' if o < 0 else 'dans le papyrus')) for o in (-8, -4, 4, 8)]),
        row([(XKm('tube_o+00_reverse'), 'X5c : autre lecteur gelé\ntube384'), (XKm('u3d_o+00_reverse'), 'X5c : autre lecteur gelé\nu3d256'), (XKm('trace_o+00_reverse'), 'X5c : autre lecteur gelé\nTRACE'), (XKm('rv3_o+00_forward'), 'TÉMOIN : X5c, ordre des plans\ninversé'), (XKm('rv3_o+00_reverse_shuffle'), 'TÉMOIN : X5c, plans\nmélangés')]),
        row([(M13('rv3_o-14_reverse'), 'X5c lu 14 voxels au-dessus de la surface\n(niveau du feuillet du dessus sur la crête)'), (M13b('rv3_o-12_reverse'), 'X5 / X5b lu 12 voxels au-dessus du maillage\n(niveau du sommet de la crête)'), (M13b('rv3_o-12_forward'), 'TÉMOIN : le même, ordre des plans\ninversé')])]
rows = [r for r in rows if r]
M = grid(rows, 'PHerc0358, site B — la marque du début de la rangée 2 (x %d–%d, y %d–%d), agrandie 2 fois. Ton linéaire 0,20 (blanc) – 0,70 (noir). Gris uniforme = hors surface.\nRien n\'est dessiné, restauré ni complété sur les données.' % (c, d, a, b), bar_px=int(round(1000 / UM * z)))
M.save(os.path.join(out, 'PHerc0358_X5c_F_marque_du_debut_de_la_rangee2_X5_X5c_profondeurs_lecteurs_temoins_sans_annotation.jpg'), quality=92); print(M.size)
A, B, C, D = 1340, 1960, 1380, 2950
rows = [[panel(tone(off[A:B, C:D]), 'X5 : rangée 2, du bord gauche du maillage au signe 3 (x %d–%d, y %d–%d)' % (C, D, A, B), 1.4)], [panel(tone(new[A:B, C:D]), 'X5c : le même endroit', 1.4)]]
M = grid(rows, 'PHerc0358, site B — moitié gauche de la rangée 2 sur X5 et sur X5c. Reader V3 gelé, moyenne de 4 passes. Ton linéaire 0,20 (blanc) – 0,70 (noir). Gris uniforme = hors surface.\nRien n\'est dessiné sur les données.', bar_px=int(round(1000 / UM * 1.4)))
M.save(os.path.join(out, 'PHerc0358_X5c_G_rangee2_moitie_gauche_X5_et_X5c_sans_annotation.jpg'), quality=92); print(M.size)
v = np.isfinite(new); ys, xs = np.nonzero(v); A, B, C, D = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
M = grid([[panel(tone(new[A:B, C:D]), 'X5c : toute la surface (7,8 cm²), moyenne de 4 passes', 0.45)]], 'PHerc0358, site B — surface X5c entière. Reader V3 gelé. Ton linéaire 0,20 (blanc) – 0,70 (noir). Gris uniforme = hors surface. Rien n\'est dessiné sur les données.', bar_px=int(round(10000 / UM * 0.45)), bar_label='1 cm')
M.save(os.path.join(out, 'PHerc0358_X5c_H_surface_entiere_sans_annotation.jpg'), quality=88); print(M.size)
