#!/usr/bin/env python3
"""panel.py OUT.png r0,r1,c0,c1 scale [geomtag=P1] [maps...] : diagnostic panel: maps, CT interface planes (original / peeled stack), gap classes"""
import sys, numpy as np, cv2
R = '/workdir/pommeret/ink0306/prix_out/fable0358_contact/'
r0, r1, c0, c1 = map(int, sys.argv[2].split(',')); sc = float(sys.argv[3]); gt = sys.argv[4] if len(sys.argv) > 4 else 'P1'
maps = sys.argv[5:] if len(sys.argv) > 5 else ['P0_rv3_o+00_reverse', gt + '_rv3_o+00_reverse', gt + '_rv3_o+00_forward']
sl = (slice(r0, r1), slice(c0, c1))
def tone(t):
    a = np.load(R + 'maps/' + t + '.npz')['array'][sl].astype(np.float32); return cv2.cvtColor((255 * (1 - np.clip((np.nan_to_num(a, nan=0.2) - 0.2) / 0.5, 0, 1))).astype(np.uint8), cv2.COLOR_GRAY2BGR)
g = np.load(R + f'keep/{gt}_geom.npz'); gw = g['gapw'][sl]; sup = g['support'][sl]; v = g['valid'][sl]
cls = np.zeros(gw.shape + (3,), np.uint8); cls[gw >= 9] = (255, 128, 0); cls[(gw >= 5) & (gw <= 8)] = (0, 200, 0); cls[(gw >= 3) & (gw <= 4)] = (0, 255, 255); cls[(gw >= 1) & (gw <= 2)] = (0, 128, 255); cls[~sup] = (0, 0, 255); cls[~v] = 0
s0 = np.load(R + 'keep/P0_stack.npy', mmap_mode='r'); s1 = np.load(R + f'keep/{gt}_stack.npy', mmap_mode='r')
def ct(s, k): return cv2.cvtColor(np.asarray(s[(k,) + sl]), cv2.COLOR_GRAY2BGR)
m1 = np.nan_to_num(np.load(R + 'maps/' + maps[1] + '.npz')['array'][sl].astype(np.float32), nan=0)
cnt, _ = cv2.findContours((m1 > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
def withc(im):
    im = im.copy(); cv2.drawContours(im, cnt, -1, (0, 220, 255), 1); return im
tiles = [tone(t) for t in maps] + [withc(cls), ct(s0, 12), withc(ct(s0, 12)), ct(s0, 10), ct(s1, 10), ct(s0, 13)]
labels = maps + ['gap class (blue open, green 5-8, yellow 3-4, orange 1-2, red none) + contour ' + maps[1], 'CT interface plane', 'same + contour', 'CT 2 vox air side (original)', 'CT 2 vox air side (peeled)', 'CT 1 vox inside']
out = []
for im, lb in zip(tiles, labels):
    im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC); cv2.putText(im, lb[:60], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1); out.append(im)
ncol = 3; rows = [np.hstack(out[i:i + ncol]) for i in range(0, len(out), ncol)]
cv2.imwrite(sys.argv[1], np.vstack(rows))
