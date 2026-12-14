#!/usr/bin/env python3
"""zones.py GEOM.npz MAP1 MAP2 ... : fraction of pixels > 0.5 by zone (row bands / interlines / blank zone right of the rows) and by gap class
(free: gap >= 5 voxels, mid 3-4, thin 1-2, contact: no gap found). Internal negative control: interlines and the right blank zone."""
import sys, numpy as np
R = '/workdir/pommeret/ink0306/prix_out/fable0358_contact/maps/'
def L(t): return np.nan_to_num(np.load(t if t.endswith('.npz') and '/' in t else R + t + '.npz')['array'].astype(np.float32), nan=0)
g = np.load(sys.argv[1]); valid = g['valid']; gapw = g['gapw']; sup = g['support']; maps = [(t.split('/')[-1][:14], L(t)) for t in sys.argv[2:]]
H, W = valid.shape; yy = np.arange(H)[:, None] * np.ones((1, W), int); xx = np.ones((H, 1), int) * np.arange(W)[None]; win = (xx >= 572) & (xx < 2740)
zones = {'rangees (R1-R4)': (((yy >= 800) & (yy < 1000)) | ((yy >= 1350) & (yy < 1700)) | ((yy >= 1950) & (yy < 2310)) | ((yy >= 2620) & (yy < 2960))) & win,
         'interligne R1-R2': (yy >= 1030) & (yy < 1320) & win, 'interligne R2-R3': (yy >= 1730) & (yy < 1920) & win, 'interligne R3-R4': (yy >= 2340) & (yy < 2590) & win,
         'blanc a droite (x>=2800)': (xx >= 2800)}
classes = {'libre': sup & (gapw >= 5), 'moyen': sup & (gapw >= 3) & (gapw <= 4), 'mince': sup & (gapw >= 1) & (gapw <= 2), 'contact': ~sup}
print('%-26s %-8s %9s ' % ('zone', 'classe', 'px') + ' '.join('%14s' % n for n, _ in maps))
for zn, z in zones.items():
    for cn, c in classes.items():
        m = z & valid & c
        if m.sum() < 100: continue
        print('%-26s %-8s %9d ' % (zn, cn, m.sum()) + ' '.join('%14.2f' % (100 * (mp[m] > .5).mean()) for _, mp in maps))
