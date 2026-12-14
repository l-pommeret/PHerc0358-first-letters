import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
T = '/dev/shm/pommeret_fable0358_2/'
S = '/workdir/pommeret/ink0306/prix_out/siteb0358_sol/'
valid = np.load(S + 'ink/B_patch/valid.npz')['array']
ink = np.load(T + 'cons0_mean.npy')
z = np.load(T + 'Bp_snap.npz'); h = z['h']; found = z['found']
st = np.load(T + 'Bp_snapstack.npy', mmap_mode='r')   # plane 12 = per-pixel interface
M = (ink > 0.6) & valid
near = ndi.binary_dilation(M, iterations=120) & ~ndi.binary_dilation(M, iterations=40) & (ink < 0.3) & valid
for nm, m in [('ink', M), ('bg', near)]:
    mm = m & found
    print(nm, 'n', int(m.sum()), 'found frac', float(found[m].mean()))
    prof = [float(np.asarray(st[k])[mm].mean()) for k in range(25)]
    sdv = [float(np.asarray(st[k])[mm].std()) for k in range(25)]
    print(' mean', np.round(prof, 1)); print(' std ', np.round(sdv, 1))
# roughness of height (fine relief) inside ink vs bg
hm = ndi.median_filter(h, 3)
for s in (2, 4, 8):
    rel = hm - ndi.gaussian_filter(hm, s)
    r2 = ndi.gaussian_filter(rel * rel, 6)
    print('relief rms sigma', s, 'ink', float(np.sqrt(r2[M & found].mean())), 'bg', float(np.sqrt(r2[near & found].mean())))
# gap (air thickness before the interface) from the original stack
st0 = np.load(T + 'Bp_stack.npy', mmap_mode='r')
