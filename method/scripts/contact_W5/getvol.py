"""getvol.py x0,x1,y0,y1,z0,z1 OUT.npy : native CT box (zyx array) saved as npy."""
import sys, os
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ct import load, STATS
x0, x1, y0, y1, z0, z1 = map(int, sys.argv[1].split(','))
out = np.lib.format.open_memmap(sys.argv[2], mode='w+', dtype='u1', shape=(z1 - z0, y1 - y0, x1 - x0))
for z in range(z0, z1, 256):
    zz = min(z1, z + 256); out[z - z0:zz - z0] = load((z, y0, x0), (zz, y1, x1), quiet=True); print('z', z, STATS, flush=True)
out.flush(); np.save(sys.argv[2].replace('.npy', '_origin.npy'), np.array([z0, y0, x0]))
