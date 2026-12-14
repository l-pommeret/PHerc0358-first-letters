"""patch_maps.py SUFFIX ... : (re)assemble one map suffix of the four second-pass windows on the two global canvases, from the src array of the canvas (window of origin of every new pixel)."""
import sys, os; sys.dont_write_bytecode = True
from lib import *
tags = {1: 'T2', 2: 'B2', 3: 'R2', 4: 'L2'}
for k in ('Gc', 'Gx'):
    g = np.load(f'{T0}/keep/{k}_geo.npz'); src = g['src']; st = g['status']; Y0, X0 = int(g['win'][0]), int(g['win'][2])
    for suf in sys.argv[1:]:
        M = np.full(st.shape, np.nan, np.float16); n = 0
        for code, tag in tags.items():
            fn = f'{T0}/maps/{tag}_{suf}.npz'
            if not os.path.exists(fn): continue
            a = np.load(fn)['array']; w = np.load(f'{T0}/keep/{tag}_ver.npz'); c = np.load(f'{T0}/keep/{tag}_chart.npz')['win']; y0, y1, x0, x1 = [int(v) for v in c]
            sl = (slice(y0 - Y0, y1 - Y0), slice(x0 - X0, x1 - X0)); m = src[sl] == code; mm = M[sl]; mm[m] = a[m]; n += int(m.sum())
        np.savez_compressed(f'{T0}/keep/{k}_{suf}.npz', array=M); print(k, suf, 'pixels', n)
