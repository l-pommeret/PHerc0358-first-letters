#!/usr/bin/env python3
"""cmpmaps.py BASE TAG1 TAG2 ... : per-mark mean response of several maps inside the marks of the baseline map (W2 components)."""
import sys, json, numpy as np
R = '/workdir/pommeret/ink0306/prix_out/fable0358_contact/maps/'
def L(t):
    p = t if t.endswith('.npz') else R + t + '.npz'
    return np.nan_to_num(np.load(p)['array'].astype(np.float32), nan=0.0)
base = L(sys.argv[1]); maps = [(t, L(t)) for t in sys.argv[2:]]
comps = json.load(open('/workdir/pommeret/ink0306/prix_out/fable0358_gauche/private/components_Wv2.json'))
names = {1:'R0 trait',2:'R1 pt',3:'R1 barre',4:'R1 signe',5:'flanc tache',6:'R2 BARRE',7:'R2 arche',8:'R2 N',9:'R2 courbe',10:'R2 Y',11:'R2 pt dr',13:'R3 I gauche',14:'R3 ptbarre',15:'R3 pt',16:'R3 montant',17:'R3 I',18:'R3 A',22:'R4 I',23:'R4 pt',24:'R4 N'}
print('%-3s %-13s %6s %5s ' % ('n', 'mark', 'px', 'base') + ' '.join('%9s' % t[-9:] for t, _ in maps))
for c in comps:
    r0, r1, c0, c1 = c['box']; b = base[r0:r1, c0:c1]; m = b > 0.5
    if m.sum() < 50: continue
    print('%-3d %-13s %6d %5.2f ' % (c['n'], names.get(c['n'], ''), m.sum(), b[m].mean()) + ' '.join('%9.2f' % mp[r0:r1, c0:c1][m].mean() for _, mp in maps))
v = base > 0
print('frac>0.5 over valid: base %.4f ' % (base[v] > 0.5).mean() + ' '.join('%s %.4f' % (t[-9:], (mp[v] > 0.5).mean()) for t, mp in maps))
print('corr with base: ' + ' '.join('%s %.3f' % (t[-9:], np.corrcoef(base[v][::7], mp[v][::7])[0, 1]) for t, mp in maps))
