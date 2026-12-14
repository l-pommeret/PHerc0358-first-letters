"""figleft.py : figures for the 'left side rises' question: (1) fibre-angle field of F1 over the CT interface plane; (2) sections along rows."""
import sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts')
from flib import *
T = '/dev/shm/pommeret_fable0358_3/'; E = '/workdir/pommeret/ink0306/prix_out/fable0358_3/evidence/'
st = np.load(T + 'F1b_stack.npy', mmap_mode='r'); g = np.load(T + 'F1b_geom.npz'); V = g['valid']; S = g['support']; H, W = V.shape
a = np.asarray(st[13]).astype(np.float32); Ve = erode(V, 15)
gq = gb(a, 2.0); gx = cv2.Sobel(gq, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(gq, cv2.CV_32F, 0, 1, ksize=3)
# horizontal fibre family only: gradients within 40 deg of vertical (structures within 40 deg of horizontal); order-2 moment of the doubled angle
th = np.arctan2(gy, gx); w = np.hypot(gx, gy); w = np.minimum(w, np.percentile(w[Ve][::13], 99)) * Ve
phi = th - np.pi / 2                              # direction of the structure
phi = (phi + np.pi / 2) % np.pi - np.pi / 2       # (-90, 90]
sel = (np.abs(phi) < np.radians(40)).astype(np.float32) * w
c2 = gb(sel * np.cos(2 * phi), 70); s2 = gb(sel * np.sin(2 * phi), 70); n2 = gb(sel, 70)
ang = np.degrees(np.arctan2(s2, c2)) / 2          # image convention: y down; positive = fibre descends to the right = rises to the left
np.save(T + 'F1_fibang.npy', ang.astype(np.float32))
B = 300; print('angle of the horizontal fibre family (deg; positive = rises towards the left), blocks of', B, 'px')
for r0 in range(900, 3400, B):
    print('rows %4d-%4d : ' % (r0, r0 + B) + ' '.join(('%+5.1f' % np.median(ang[r0:r0 + B, c0:c0 + B][Ve[r0:r0 + B, c0:c0 + B]])) if Ve[r0:r0 + B, c0:c0 + B].mean() > .35 else '    .' for c0 in range(0, W, B)))
# figure 1: CT plane with angle colour overlay (hue), window rectangle
base = n8(np.asarray(st[12]), 60, 190); hsv = np.zeros((H, W, 3), np.uint8)
hsv[..., 0] = np.clip(60 - ang * 3, 0, 120).astype(np.uint8)   # green = 0 deg, red = +20 deg (rises to the left), blue = -20
hsv[..., 1] = np.clip(np.abs(ang) * 25, 0, 255).astype(np.uint8); hsv[..., 2] = base
rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR); rgb[~V] = (235, 235, 235)
cv2.rectangle(rgb, (510, 940), (2442, 3300), (0, 0, 0), 5)
for yy in (1500, 1700, 2380): cv2.line(rgb, (0, yy), (1400, yy), (255, 255, 255), 3)
sm = cv2.resize(rgb, None, fx=.4, fy=.4, interpolation=cv2.INTER_AREA)
cv2.putText(sm, 'teinte = angle des fibres horizontales : vert 0, rouge +20 deg (remonte a gauche), bleu -20 deg ; cadre noir = fenetre 4 cm2', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1, cv2.LINE_AA)
cv2.imwrite(E + 'gauche_angle_des_fibres_F1.png', sm)
# figure 2: sections along rows (depth x8), x = 0..1400
rows = []
for yy in (1500, 1700, 2380):
    sec = np.asarray(st[:, yy, 0:1400]); im = cv2.resize(n8(sec, 40, 200), None, fx=1, fy=8, interpolation=cv2.INTER_NEAREST); im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    sup = S[yy, 0:1400]; bar = np.full((10, 1400, 3), 255, np.uint8); bar[:, sup] = (0, 150, 0); bar[:, ~V[yy, 0:1400]] = (200, 200, 200)
    lab = np.full((26, 1400, 3), 255, np.uint8); cv2.putText(lab, f'F1, coupe le long de y = {yy} px, x = 0..1400 ; profondeur -12..+12 voxels (x8) ; vert = interface mesuree', (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
    rows += [lab, bar, im]
cv2.imwrite(E + 'gauche_coupes_le_long_des_rangees.png', np.concatenate(rows, 0))
