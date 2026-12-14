import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
from scipy import ndimage as ndi
M = '/workdir/pommeret/ink0306/prix_out/fable0358_2/maps/'; T = '/dev/shm/pommeret_fable0358_2/'; O = '/workdir/pommeret/ink0306/prix_out/fable0358_2/view/'
tag = sys.argv[1]
st = np.load(T + f'{tag}_stack.npy', mmap_mode='r'); g = np.load(T + f'{tag}_geom.npz'); S = g['support']; V = g['valid']
rv3 = np.nan_to_num(np.load(f'{M}{tag}_rv3_o+00_reverse.npz')['array'].astype(np.float32))
res = {}
for name, planes in [('p12', (12,)), ('p13', (13,)), ('p11', (11,)), ('p12_14', (12, 13, 14))]:
    a = np.mean([np.asarray(st[k]).astype(np.float32) for k in planes], 0)
    for sg in (1.0, 2.0):
        lg = ndi.gaussian_laplace(a, sg)
        e = ndi.gaussian_filter(np.abs(lg), 10) / np.maximum(ndi.gaussian_filter(a, 10), 20)
        # also signed: dark cracks -> positive LoG
        d = ndi.gaussian_filter(np.maximum(lg, 0), 10) / np.maximum(ndi.gaussian_filter(a, 10), 20)
        Sc = ndi.binary_erosion(ndi.binary_closing(S, iterations=3), iterations=12)
        for nm2, f in (('abs', e), ('dark', d)):
            r = np.corrcoef(f[Sc][::5], rv3[Sc][::5])[0, 1]; res[f'{name}_s{sg}_{nm2}'] = (float(r), f)
for k, (r, f) in sorted(res.items(), key=lambda kv: -kv[1][0]): print(k, round(r, 3))
best = max(res.items(), key=lambda kv: kv[1][0]); f = best[1][1]; Sc = ndi.binary_closing(S, iterations=3)
lo, hi = np.percentile(f[Sc], [30, 99.5]); t = (255 * (1 - np.clip((f - lo) / (hi - lo), 0, 1))).astype(np.uint8); t[~Sc] = 200
Image.fromarray(t[::2, ::2]).save(O + f'{tag}_crackle.png'); np.save(T + f'{tag}_crackle.npy', f.astype(np.float32)); print('best', best[0])
