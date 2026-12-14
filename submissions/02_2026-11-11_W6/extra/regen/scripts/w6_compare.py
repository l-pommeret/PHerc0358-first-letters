"""w6_compare.py : does the re-flattened surface read the same as W5 and W2?  (3D correspondence, pixel by pixel)."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w6lib import *
P, N, valid = geom(); H, W = valid.shape
res = {}
c6 = L('W6_cons_rv3tta'); s6 = L('W6_rv3_o+00_reverse'); ss = L('W6s_rv3_o+00_reverse')[:H, :W]
m = valid & np.isfinite(s6) & np.isfinite(ss)
res['W6 (stack rendered from the mesh) vs W6s (stack snapped pixel by pixel), single pass'] = dict(corr=float(np.corrcoef(s6[m], ss[m])[0, 1]), frac_gt05=[float((s6[m] > .5).mean()), float((ss[m] > .5).mean())])
C = '/workdir/pommeret/ink0306/prix_out/'
for nm, mp, gm in [('W5 consensus (fable0358_contact)', C + 'fable0358_contact/maps/W5_cons_rv3tta.npz', C + 'fable0358_contact/keep/W5_geom.npz'),
                   ('W2 consensus (fable0358_gauche)', C + 'fable0358_gauche/maps/Wv2_cons_rv3tta.npz', C + 'fable0358_gauche/keep/Wv2_geom.npz')]:
    a = np.load(mp)['array'].astype(np.float32); g = np.load(gm); t = transport(a, g['Q'].astype(np.float32), g['valid'], P, valid, st=2)
    m = valid & np.isfinite(t) & np.isfinite(c6)
    res['W6 consensus vs ' + nm] = dict(common_mm2=float(m.sum() * 4 * MM ** 2), corr=float(np.corrcoef(c6[m], t[m])[0, 1]), frac_gt05=[float((c6[m] > .5).mean()), float((t[m] > .5).mean())],
                                        dice_gt05=float(2 * ((c6[m] > .5) & (t[m] > .5)).sum() / max(1, (c6[m] > .5).sum() + (t[m] > .5).sum())))
    np.savez_compressed(B + 'keep/transported_%s.npz' % nm.split()[0], array=t.astype(np.float16))
for tag in ['rv3_o+00_reverse', 'rv3_o+00_forward', 'rv3_o+00_reverse_shuffle', 'rv3_o-02_reverse', 'rv3_o+02_reverse', 'rv3_o+00_reverse_r90', 'cons_rv3tta', 'tube_o+00_reverse', 'tube_o+00_forward', 'u3d_o+00_reverse', 'u3d_o+00_forward', 'trace_o+00_reverse', 'trace_o+00_forward']:
    if os.path.exists(B + 'maps/W6_%s.npz' % tag):
        a = L('W6_' + tag); m = valid & np.isfinite(a); res['frac>0.5 ' + tag] = round(float((a[m] > .5).mean()), 5); res['corr_with_consensus ' + tag] = round(float(np.corrcoef(a[m], c6[m])[0, 1]), 4)
json.dump(res, open(B + 'private/W6_compare.json', 'w'), indent=1); print(json.dumps(res, indent=1))
