"""p4_explo2.py OUTDIR : plate of the EXPLORATION no. 2 (not a surface): row 3 between signs 6 and 7, where the reading on the followed face shows a large mark that the image of X5 does not show.
Panels: image of X5 ; X5 read on the followed face (all 71 blocks), mean of 4 passes ; strict reading ; the map of the sheet above read on its own surface by fable0358_u1b (carried into the chart of X5
by fable0358_audit) ; control (reversed plane order).  No drawn stroke; legends in the margins; no title names a letter."""
import sys, os, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plib import *
out = sys.argv[1]; os.makedirs(out, exist_ok=True); E = 'explo2/maps/XE_'; L = lambda p: np.load(p + '.npz')['array'].astype(np.float32)
off = L('/dev/shm/pommeret_fable0358_x5/maps/XJ_cons_rv3tta'); cons = np.nanmean(np.stack([L(E + t) for t in ('rv3_o+00_reverse', 'rv3_o-02_reverse', 'rv3_o+02_reverse', 'rv3_o+00_reverse_r90')]), 0)
mn = np.nanmin(np.stack([L(E + 'rv3_o%+03d_reverse' % o) for o in (-4, -2, 0, 2, 4)]), 0); fw = L(E + 'rv3_o+00_forward')
z = np.load('/workdir/pommeret/ink0306/prix_out/fable0358_audit/maps/PHerc0358_audit_neighbour_sheets_own_surface_maps_in_X5_chart.npz'); u = z['U1_cons']; U1 = np.full(off.shape, np.nan, np.float32); U1[112:112 + u.shape[0], 92:92 + u.shape[1]] = np.where(u == 255, np.nan, u.astype(np.float32) / 255.)
a, b, c, d = 1960, 2400, 1980, 2700; zf = 1.3; P_ = lambda img, t: panel(tone(img[a:b, c:d]), t, zf, fs=14)
rows = [[P_(off, 'X5 (image de la soumission)\nrangée 3 entre le signe du flanc et la haste à point (x %d–%d, y %d–%d)' % (c, d, a, b)), P_(cons, 'EXPLORATION : X5 lue sur la face suivie dans les 71 blocs\nmoyenne de 4 passes')],
        [P_(mn, 'EXPLORATION : lecture stricte\n(minimum de −4 à +4)'), P_(U1, 'Feuillet du dessus lu sur sa propre surface (étude u1b),\nreporté à l\'aplomb dans la carte de X5')],
        [P_(fw, 'TÉMOIN : EXPLORATION, ordre des plans\ninversé')]]
M = grid(rows, 'PHerc0358, site B — VARIANTE D\'EXPLORATION (ce n\'est ni X5b ni X5c) : la face suivie depuis les signes monte ici sur le feuillet du dessus ; les tests du CT refusent ces blocs.\nTon linéaire 0,20 (blanc) – 0,70 (noir). Gris uniforme = hors surface ou sans donnée. Rien n\'est dessiné, restauré ni complété sur les données.', bar_px=int(round(1000 / UM * zf)))
M.save(os.path.join(out, 'PHerc0358_EXPLORATION2_rangee3_entre_signes_6_et_7_X5_face_suivie_feuillet_du_dessus_temoin_sans_annotation.jpg'), quality=90); print(M.size)
