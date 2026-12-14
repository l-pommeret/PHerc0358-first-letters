"""cropchart.py IN_chart.npz OUT_chart.npz y0,y1,x0,x1 : crop a chart (P, N, valid[, src])."""
import sys, numpy as np
sys.dont_write_bytecode = True
g = np.load(sys.argv[1]); y0, y1, x0, x1 = map(int, sys.argv[3].split(',')); d = {k: g[k][..., y0:y1, x0:x1] for k in ('P', 'N', 'valid', 'src') if k in g.files}
d['crop'] = np.array([y0, y1, x0, x1]); 
for k in g.files:
    if k not in d: d[k] = g[k]
np.savez_compressed(sys.argv[2], **d); print('crop', d['valid'].shape, 'valid mm2', d['valid'].sum() * 9.362e-3 ** 2)
