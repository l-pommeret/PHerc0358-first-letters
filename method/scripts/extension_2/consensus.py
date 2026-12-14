"""consensus.py NAME : mean of Reader V3 passes (offsets 0,-2,+2 and 90-degree input rotation) -> maps/NAME_cons_rv3tta.npz ;
geometric mean of four readers -> maps/NAME_geo4.npz"""
import sys, numpy as np, os
sys.dont_write_bytecode = True
n = sys.argv[1]; L = lambda t: np.load('maps/%s_%s.npz' % (n, t))['array'].astype(np.float32)
tags = [t for t in ['rv3_o+00_reverse', 'rv3_o-02_reverse', 'rv3_o+02_reverse', 'rv3_o+00_reverse_r90'] if os.path.exists('maps/%s_%s.npz' % (n, t))]
c = np.nanmean(np.stack([L(t) for t in tags]), 0); np.savez_compressed('maps/%s_cons_rv3tta.npz' % n, array=c.astype(np.float16)); print('consensus of', tags, 'frac>0.5', float(np.nanmean(c > 0.5)))
t4 = ['rv3_o+00_reverse', 'tube_o+00_reverse', 'u3d_o+00_reverse', 'trace_o+00_reverse']
if all(os.path.exists('maps/%s_%s.npz' % (n, t)) for t in t4):
    gm = np.exp(np.nanmean(np.log(np.clip(np.stack([L(t) for t in t4]), 1e-3, 1)), 0)); np.savez_compressed('maps/%s_geo4.npz' % n, array=gm.astype(np.float16)); print('geo4 frac>0.5', float(np.nanmean(gm > 0.5)))
