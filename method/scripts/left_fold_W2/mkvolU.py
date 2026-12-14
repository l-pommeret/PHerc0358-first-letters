import numpy as np, os, sys
sys.dont_write_bytecode = True
# union box: x 1856-3136, y 3712-5632, z 8448-11008
z0, y0, x0 = 8448, 3712, 1856; U = np.lib.format.open_memmap('keep/volU.npy', mode='w+', dtype='u1', shape=(2560, 1920, 1280))
for name in ['volA', 'volB', 'volC']:
    a = np.load('keep/%s.npy' % name, mmap_mode='r'); o = np.load('keep/%s_origin.npy' % name)
    U[o[0] - z0:o[0] - z0 + a.shape[0], o[1] - y0:o[1] - y0 + a.shape[1], o[2] - x0:o[2] - x0 + a.shape[2]] = a; print(name, o, a.shape, flush=True)
U.flush(); np.save('keep/volU_origin.npy', np.array([z0, y0, x0]))
