"""consensus.py TAG : multi-model / multi-TTA consensus maps for a surface stack tag (saved as npz 'array')."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
M = '/workdir/pommeret/ink0306/prix_out/fable0358_2/maps/'; tag = sys.argv[1]
def L(n):
    p = f'{M}{tag}_{n}.npz'
    return np.load(p)['array'].astype(np.float32) if os.path.exists(p) else None
rv = [L(n) for n in ('rv3_o+00_reverse', 'rv3_o-02_reverse', 'rv3_o+02_reverse', 'rv3_o+00_reverse_r90')]; rv = [a for a in rv if a is not None]
rvm = np.nanmean(np.stack(rv), 0)
oth = [L(n) for n in ('tube_o+00_reverse', 'u3d_o+00_reverse', 'trace_o+00_reverse')]; oth = [a for a in oth if a is not None]
np.savez_compressed(f'{M}{tag}_cons_rv3tta.npz', array=rvm.astype(np.float16))
if oth:
    allm = np.nanmean(np.stack([rvm] + oth), 0); np.savez_compressed(f'{M}{tag}_cons_mean4.npz', array=allm.astype(np.float16))
    gm = np.exp(np.nanmean(np.log(np.clip(np.stack([rvm] + oth), 1e-3, 1)), 0)); np.savez_compressed(f'{M}{tag}_cons_geo4.npz', array=gm.astype(np.float16))
    v = np.isfinite(rvm)
    for n, a in zip(('tube', 'u3d', 'trace'), oth): print(n, 'corr with rv3', round(float(np.corrcoef(np.nan_to_num(a)[v][::7], rvm[v][::7])[0, 1]), 3))
print('variants rv3', len(rv), 'others', len(oth))
