"""p1_planches.py OUTDIR : plates for the papyrologists, WITHOUT any drawn, restored or completed stroke (legends, scale and ticks in the margins only; no title names a letter).
 A  the window of the submission image on X5 and on X5b (Reader V3, mean of 4 passes, same tone)
 B  left half of row 3 (x 1380-2950), X5 and X5b, enlarged 1.4 times
 C  the sign of the flank of row 3 (sign 6), enlarged 2 times: X5, X5b, strict reading, five depths, two controls, three other readers, the stack of the official tool
 D  the whole surface X5b"""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plib import *
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
L = lambda p: np.load(p)['array'].astype(np.float32)
off = L('/dev/shm/pommeret_fable0358_x5/maps/XJ_cons_rv3tta.npz'); new = L('maps/XK_cons_rv3tta.npz'); WIN = json.load(open('/workdir/pommeret/pherc0358-first-letters/soumission/final/PHerc0358_siteB_X5.json'))['window_chart_px_y0_y1_x0_x1']
A, B, C, D = WIN
rows = [[panel(tone(off[A:B, C:D]), 'X5 : fenêtre de l\'image de la soumission (x %d–%d, y %d–%d de la carte)' % (C, D, A, B), 0.7)], [panel(tone(new[A:B, C:D]), 'X5b : la même fenêtre, même ton, toute la carte relue (maillage corrigé puis ré-aplani localement)', 0.7)]]
M = grid(rows, 'PHerc0358, site B — fenêtre de l\'image de la soumission sur X5 et sur X5b. Lecteur Reader V3 gelé, moyenne de 4 passes. Ton linéaire 0,20 (blanc) – 0,70 (noir).\nGris uniforme = hors surface. Rien n\'est dessiné, restauré ni complété sur les données.', bar_px=int(round(10000 / UM * 0.7)), bar_label='1 cm')
M.save(os.path.join(out, 'PHerc0358_X5b_A_fenetre_de_la_soumission_X5_et_X5b_sans_annotation.jpg'), quality=90); print(M.size)
A, B, C, D = 1950, 2600, 1380, 2950
rows = [[panel(tone(off[A:B, C:D]), 'X5 : rangée 3, du bord gauche du maillage au signe 7 (x %d–%d, y %d–%d)' % (C, D, A, B), 1.4)], [panel(tone(new[A:B, C:D]), 'X5b : le même endroit', 1.4)]]
M = grid(rows, 'PHerc0358, site B — moitié gauche de la rangée 3 sur X5 et sur X5b. Reader V3 gelé, moyenne de 4 passes. Ton linéaire 0,20 (blanc) – 0,70 (noir). Gris uniforme = hors surface.\nRien n\'est dessiné sur les données.', bar_px=int(round(1000 / UM * 1.4)))
M.save(os.path.join(out, 'PHerc0358_X5b_B_rangee3_moitie_gauche_X5_et_X5b_sans_annotation.jpg'), quality=92); print(M.size)
# ---- C : sign 6
a, b, c, d = 2040, 2500, 1420, 1980; z = 2.0; S6 = lambda t: np.pad(L('maps/S6_%s.npz' % t), ((0, 0), (0, 0)))[a - 1940:b - 1940, c - 1380:d - 1380]; XK = lambda t: L('maps/XK_%s.npz' % t)[a:b, c:d]
strict = np.min(np.stack([np.nan_to_num(S6('rv3_o%+03d_reverse' % o), nan=0) for o in (-4, -2, 0, 2, 4)]), 0); strict[~np.isfinite(S6('rv3_o+00_reverse'))] = np.nan
def vcm(t):
    m = np.full((760, 700), np.nan, np.float32); x = L('maps/VC25_%s.npz' % t); m[:x.shape[0], :x.shape[1]] = x; return m[a - 1940:b - 1940, c - 1380:d - 1380]
vcc = np.nanmean(np.stack([vcm(t) for t in ('rv3_o+00_reverse', 'rv3_o-02_reverse', 'rv3_o+02_reverse', 'rv3_o+00_reverse_r90')]), 0)
P_ = lambda img, t: panel(tone(img), t, z, fs=15)
rows = [[P_(off[a:b, c:d], 'X5 (image de la soumission)\nmoyenne de 4 passes'), P_(new[a:b, c:d], 'X5b\nmoyenne de 4 passes'), P_(strict, 'X5b : lecture stricte\n(minimum de −4 à +4 voxels)'), P_(vcc, 'X5b : pile rendue par l\'outil officiel\nvc_render_tifxyz, moyenne de 4 passes')],
        [P_(S6('rv3_o%+03d_reverse' % o), 'X5b, lecteur %+d voxels\n(%s)' % (o, 'vers l\'air' if o < 0 else ('dans le papyrus' if o > 0 else 'sur la surface'))) for o in (-8, -4, 0, 4, 8)],
        [P_(XK('tube_o+00_reverse'), 'X5b : autre lecteur gelé\ntube384'), P_(XK('u3d_o+00_reverse'), 'X5b : autre lecteur gelé\nu3d256'), P_(XK('trace_o+00_reverse'), 'X5b : autre lecteur gelé\nTRACE'), P_(S6('rv3_o+00_forward'), 'TÉMOIN : X5b, ordre des plans\ninversé'), P_(S6('rv3_o+00_reverse_shuffle'), 'TÉMOIN : X5b, plans\nmélangés')]]
M = grid(rows, 'PHerc0358, site B — le signe du flanc de la rangée 3 (x %d–%d, y %d–%d), agrandi 2 fois. Ton linéaire 0,20 (blanc) – 0,70 (noir). Gris uniforme = hors surface.\nRien n\'est dessiné, restauré ni complété sur les données.' % (c, d, a, b), bar_px=int(round(1000 / UM * z)))
M.save(os.path.join(out, 'PHerc0358_X5b_C_signe_du_flanc_rangee3_X5_X5b_profondeurs_lecteurs_temoins_outil_officiel_sans_annotation.jpg'), quality=92); print(M.size)
# ---- D : whole surface
v = np.isfinite(new); ys, xs = np.nonzero(v); A, B, C, D = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
M = grid([[panel(tone(new[A:B, C:D]), 'X5b : toute la surface (7,8 cm²), moyenne de 4 passes', 0.45)]], 'PHerc0358, site B — surface X5b entière. Reader V3 gelé. Ton linéaire 0,20 (blanc) – 0,70 (noir). Gris uniforme = hors surface. Rien n\'est dessiné sur les données.', bar_px=int(round(10000 / UM * 0.45)), bar_label='1 cm')
M.save(os.path.join(out, 'PHerc0358_X5b_D_surface_entiere_sans_annotation.jpg'), quality=88); print(M.size)
