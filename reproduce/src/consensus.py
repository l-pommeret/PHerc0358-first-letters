"""consensus.py MAPDIR TAG CHART.npz : mean of the four Reader V3 passes of the submitted image
(offsets 0, -2, +2 voxels and the input rotated by 90 degrees, normal depth order) -> MAPDIR/TAG_cons_rv3tta.npz, and the
same mean in the reversed depth order (control) -> MAPDIR/TAG_cons_rv3tta_FORWARD.npz.
(Same formulas and order as method/scripts/final_X5/consensus.py and x5_post2.sh.)"""
import sys, os, numpy as np
sys.dont_write_bytecode = True
d, n, chart = sys.argv[1], sys.argv[2], sys.argv[3]
L = lambda t: np.load(os.path.join(d, '%s_%s.npz' % (n, t)))['array'].astype(np.float32)
tags = ['rv3_o+00_reverse', 'rv3_o-02_reverse', 'rv3_o+02_reverse', 'rv3_o+00_reverse_r90']
c = np.nanmean(np.stack([L(t) for t in tags]), 0); np.savez_compressed(os.path.join(d, '%s_cons_rv3tta.npz' % n), array=c.astype(np.float16))
print('consensus of', tags, 'frac>0.5', float(np.nanmean(c > 0.5)))
ftags = ['rv3_o+00_forward', 'rv3_o-02_forward', 'rv3_o+02_forward', 'rv3_o+00_forward_r90']
if all(os.path.exists(os.path.join(d, '%s_%s.npz' % (n, t))) for t in ftags):
    H, W = np.load(chart)['valid'].shape
    fwc = np.nanmean(np.stack([L(t)[:H, :W] for t in ftags]), 0); np.savez_compressed(os.path.join(d, '%s_cons_rv3tta_FORWARD.npz' % n), array=fwc.astype(np.float16))
    print('reversed-order consensus of', ftags, 'frac>0.5', float(np.nanmean(fwc > 0.5)))
