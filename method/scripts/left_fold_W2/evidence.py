"""evidence.py : non-neutral evidence figures for the report (fold section, before/after of the left end of row 2, readers and controls, CT interface)."""
import sys, os, numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from chartlib import Chart, luc_strokes
B = '/workdir/pommeret/ink0306/prix_out/fable0358_gauche/'; K = '/workdir/pommeret/ink0306/prix_out/fable0358_2/'
def lab(im, txt, org=(12, 34), sc=1.0, col=(255, 255, 255)):
    cv2.putText(im, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 5, cv2.LINE_AA); cv2.putText(im, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2, cv2.LINE_AA); return im
def tone(a, v, lo=0.2, hi=0.7):
    t = (255 * (1 - np.clip((np.nan_to_num(a) - lo) / (hi - lo), 0, 1))).astype(np.uint8); t[~v] = 205; return cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
def ctim(p): return cv2.cvtColor(np.clip((p.astype(np.float32) - 60) * 2.2, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
L = lambda n: np.load(B + 'maps/%s.npz' % n)['array'].astype(np.float32)
g = np.load(B + 'keep/Wv2_geom.npz'); V = g['valid']; st = np.load(B + 'keep/Wv2_stack.npy', mmap_mode='r')
# ---- 1. readers and controls on the 4 cm2 window
y0, y1, x0, x1 = 798, 2934, 572, 2708; v = V[y0:y1, x0:x1]
tiles = [('Reader V3, ordre lu', 'Wv2_rv3_o+00_reverse'), ('tube384', 'Wv2_tube_o+00_reverse'), ('u3d256', 'Wv2_u3d_o+00_reverse'), ('TRACE', 'Wv2_trace_o+00_reverse'),
         ('TEMOIN ordre inverse', 'Wv2_rv3_o+00_forward'), ('TEMOIN plans permutes', 'Wv2_rv3_o+00_reverse_shuffle'), ('Reader V3 a -4 voxels', 'Wv2_rv3_o-04_reverse'), ('Reader V3, entree tournee 90', 'Wv2_rv3_o+00_reverse_r90')]
ims = [lab(cv2.resize(tone(L(n)[y0:y1, x0:x1], v), None, fx=.42, fy=.42, interpolation=cv2.INTER_AREA), t, col=(0, 80, 220)) for t, n in tiles]
cv2.imwrite(B + 'evidence/W2_fenetre_lecteurs_et_temoins.png', np.vstack([np.hstack(ims[:4]), np.hstack(ims[4:])]))
# ---- 2. CT at the interface, same window, alone and with the reader contour
ct = ctim(np.asarray(st[12, y0:y1, x0:x1])); c = np.nan_to_num(L('Wv2_cons_rv3tta'))[y0:y1, x0:x1]; ov = ct.copy()
cs, _ = cv2.findContours((c > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(ov, cs, -1, (0, 200, 255), 2)
cv2.imwrite(B + 'evidence/W2_fenetre_CT_interface.png', ct); cv2.imwrite(B + 'evidence/W2_fenetre_CT_interface_contours_lecteur.png', ov)
# ---- 3. before / after of the left end of row 2 (F1 of study 2  vs  W2), CT interface and Reader V3, with Luc's strokes
stf = np.load(K + 'keep/F1_stack.npy', mmap_mode='r'); gf = np.load(K + 'keep/F1_geom.npz'); mf = np.load(K + 'maps/F1_rv3_o+00_reverse.npz')['array'].astype(np.float32)
fy0, fy1, fx0, fx1 = 1250, 2050, 0, 1500; wy0, wy1, wx0, wx1 = 1100, 1900, 300, 1800
def panel(ctp, mp, vv, geo, oy, ox, title):
    a = ctim(ctp); b = tone(mp, vv); a2 = a.copy(); C = Chart(geo, np.ones(geo.shape[1:], bool) if vv is None else None, st=4) if False else None
    return a, b
aF = ctim(np.asarray(stf[12, fy0:fy1, fx0:fx1])); bF = tone(mf[fy0:fy1, fx0:fx1], gf['valid'][fy0:fy1, fx0:fx1])
aW = ctim(np.asarray(st[12, wy0:wy1, wx0:wx1])); bW = tone(L('Wv2_rv3_o+00_reverse')[wy0:wy1, wx0:wx1], V[wy0:wy1, wx0:wx1])
CF = Chart(gf['Q'], gf['valid']); CW = Chart(g['Q'], V)
for nm, pts in luc_strokes():
    if 'gamma' not in nm: continue
    for C, im, oy, ox in ((CF, aF, fy0, fx0), (CW, aW, wy0, wx0)):
        y, x, d = C.locate(pts)
        for i in range(len(y) - 1):
            if d[i] < 8 and d[i + 1] < 8: cv2.line(im, (int(x[i] - ox), int(y[i] - oy)), (int(x[i + 1] - ox), int(y[i + 1] - oy)), (0, 165, 255), 2)
top = np.hstack([lab(aF, 'AVANT (F1, etude 2) : CT a l interface, traits de Luc en orange'), lab(bF, 'AVANT : Reader V3', col=(0, 80, 220))])
bot = np.hstack([lab(aW, 'APRES (W2, pli deroule) : CT a l interface, memes traits reportes en 3D'), lab(bW, 'APRES : Reader V3', col=(0, 80, 220))])
cv2.imwrite(B + 'evidence/gamma_avant_apres_F1_W2.png', cv2.resize(np.vstack([top, bot]), None, fx=.7, fy=.7, interpolation=cv2.INTER_AREA))
print('evidence written')
