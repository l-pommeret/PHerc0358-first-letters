import sys, numpy as np, zarr
sys.dont_write_bytecode = True
F = '/workdir/pommeret/ink0306/prix_out/fable0358/faces/'; T = '/dev/shm/pommeret_fable0358_2/'
for nm, c in [('nhm', 'c001'), ('nhm', 'c000'), ('hz2', 'c037'), ('a003t11', 'c001'), ('a004t12', 'c000'), ('hz1', 'c018')]:
    a = np.asarray(zarr.open(F + f'{nm}/{c}.zarr', mode='r')[:]); np.save(T + f'ctl_{nm}_{c}.npy', a); print(nm, c, a.shape, a.dtype)
