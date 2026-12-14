import sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/people/pommeret/vesuvius/agents/fable0358_2/scripts')
from snaplib import *
from scipy import ndimage as ndi
T = '/dev/shm/pommeret_fable0358_2/'
S = '/workdir/pommeret/ink0306/prix_out/siteb0358_sol/'
st = np.load(T + 'Bp_stack.npy', mmap_mode='r'); valid = np.load(S + 'ink/B_patch/valid.npz')['array']
z = np.load(T + 'Bp_snap.npz'); h = z['h']; found = z['found']; prior = z['prior']
for sig in map(float, sys.argv[1:]):
    hm = ndi.median_filter(np.where(found, h, prior), 5)
    w = (found & valid).astype(np.float32)
    a = ndi.gaussian_filter(hm * w, sig); b = ndi.gaussian_filter(w, sig)
    hs = np.where(b > 0.05, a / np.maximum(b, 1e-4), ndi.gaussian_filter(prior, sig))
    out = recentre(np.asarray(st), hs.astype(np.float32), 12); out[:, ~valid] = 0
    np.save(T + f'Bp_snap_s{int(sig)}.npy', out); print('sig', sig, 'resid std on found', float(np.std((h - hs)[found & valid])))
