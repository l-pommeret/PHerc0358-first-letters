"""mkgeom.py CHART.npz SURF_geom.npz OUT_geom.npz [half] : 3D position field Q of a peeled surface (Q = P - (hs - half) N)."""
import sys, numpy as np
sys.dont_write_bytecode = True
c = np.load(sys.argv[1]); g = np.load(sys.argv[2]); half = int(sys.argv[4]) if len(sys.argv) > 4 else 56
P = c['P'].astype(np.float32); N = c['N'].astype(np.float32); Q = P - (g['hs'] - half)[None] * N
np.savez_compressed(sys.argv[3], Q=Q.astype(np.float32), N=N.astype(np.float16), valid=g['valid'], support=g['support'], hs=g['hs'])
print('Q', Q.shape, 'valid', int(g['valid'].sum()), 'support', int(g['support'].sum()), 'support mm2', g['support'].sum() * 9.362e-3 ** 2)
