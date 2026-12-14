"""loadblock.py z0 z1 y0 y1 x0 x1 OUT.npy : native CT block (zyx, uint8) + OUT_origin.npy"""
import sys, os
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, ct
z0, z1, y0, y1, x0, x1 = map(int, sys.argv[1:7]); out = sys.argv[7]
v = ct.load((z0, y0, x0), (z1, y1, x1)); np.save(out, v); np.save(out.replace('.npy', '_origin.npy'), np.array([z0, y0, x0]))
print(v.shape, v.mean(), (v == 0).mean(), ct.STATS)
