"""p2_explo.py OUTDIR : plate of the EXPLORATION variant (not X5b): places where a candidate block that is NOT corrected in X5b shows a mark when it is read on the followed face.
No drawn stroke; legends in the margins; no title names a letter."""
import sys, os, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plib import *
out = sys.argv[1]; os.makedirs(out, exist_ok=True); E = 'explo/maps/XE_'; L = lambda p: np.load(p + '.npz')['array'].astype(np.float32)
off = L('/dev/shm/pommeret_fable0358_x5/maps/XJ_cons_rv3tta'); cons = np.nanmean(np.stack([L(E + t) for t in ('rv3_o+00_reverse', 'rv3_o-02_reverse', 'rv3_o+02_reverse', 'rv3_o+00_reverse_r90')]), 0)
mn = np.nanmin(np.stack([L(E + 'rv3_o%+03d_reverse' % o) for o in (-4, -2, 0, 2, 4)]), 0); fw = L(E + 'rv3_o+00_forward'); sh = L(E + 'rv3_o+00_reverse_shuffle'); tu = L(E + 'tube_o+00_reverse'); u3 = L(E + 'u3d_o+00_reverse')
rows = []
for nm, (a, b, c, d) in (('rangée 1, milieu (x 3100–3700, y 760–1300)', (760, 1300, 3100, 3700)), ('rangée 1, extrémité gauche (x 1380–2100, y 760–1260)', (760, 1260, 1380, 2100)), ('début de la rangée 2 (x 1500–2150, y 1340–1700)', (1340, 1700, 1500, 2150))):
    z = 1.0; P_ = lambda img, t: panel(tone(img[a:b, c:d]), t, z, fs=14)
    rows.append([P_(off, 'X5 (image de la soumission)\n' + nm), P_(cons, 'EXPLORATION : face suivie\nmoyenne de 4 passes'), P_(mn, 'EXPLORATION : lecture stricte\n(minimum de −4 à +4)'), P_(u3, 'EXPLORATION : autre lecteur\nu3d256'), P_(tu, 'EXPLORATION : autre lecteur\ntube384'), P_(fw, 'TÉMOIN : ordre des plans\ninversé'), P_(sh, 'TÉMOIN : plans\nmélangés')])
M = grid(rows, 'PHerc0358, site B — VARIANTE D\'EXPLORATION (ce n\'est pas la surface X5b) : X5 lue sur la face suivie dans des blocs candidats non corrigés. Ton linéaire 0,20 (blanc) – 0,70 (noir).\nGris uniforme = hors surface. Rien n\'est dessiné, restauré ni complété sur les données.', bar_px=int(round(1000 / UM)))
M.save(os.path.join(out, 'PHerc0358_EXPLORATION_blocs_candidats_non_corriges_face_suivie_X5_lecteurs_temoins_sans_annotation.jpg'), quality=90); print(M.size)
