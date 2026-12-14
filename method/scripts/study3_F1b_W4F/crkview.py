import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
from scipy import ndimage as ndi
z = np.load('F1_crk.npz'); valid = z['valid']; rv = np.nan_to_num(np.load('F1_rv3cons.npy'))
g = np.load('/workdir/pommeret/ink0306/prix_out/fable0358_2/keep/F1_geom.npz'); S = g['support']
Se = ndi.binary_erosion(ndi.binary_closing(S, iterations=3), iterations=12); np.save('F1_Se.npy', Se)
print('support eroded frac', Se.mean())
out = {}
for dk in range(-4, 4):
    for kind in ('off', 'all'):
        a = z[f'{kind}{dk:+d}'].astype(np.float32); a = np.minimum(a, np.percentile(a[Se][::7], 99.5))
        for s in (6, 12):
            f = ndi.gaussian_filter(a, s); r = np.corrcoef(f[Se][::5], rv[Se][::5])[0, 1]; out[(kind, dk, s)] = r
        print(kind, dk, 'mean on support', round(float(a[Se].mean()), 2), 'corr s6 %.3f s12 %.3f' % (out[(kind, dk, 6)], out[(kind, dk, 12)]), flush=True)
