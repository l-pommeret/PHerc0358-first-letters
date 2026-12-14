"""x_compare.py A B MAPTAG [signdefA.json signdefB_out.json] : same reader map on two charts of the same sheet, compared at the same 3D points
(nearest neighbour < 2.5 voxels): correlation, Dice of the pixels above 0.5, per-sign Dice ; optional transfer of the sign search boxes from A to B."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from xlib import *
A_, B_, tag = sys.argv[1:4]
PA, NA, VA = geom(A_); PB, NB, VB = geom(B_); mA = np.nan_to_num(L('%s_%s' % (A_, tag)))[:VA.shape[0], :VA.shape[1]]; mB = np.nan_to_num(L('%s_%s' % (B_, tag)))[:VB.shape[0], :VB.shape[1]]
t = transport(mA, PA, VA, PB, VB, st=2); f = np.isfinite(t); a = t[f]; b = mB[f]
print('%s on %s vs %s (%s): common px %d (x4) ; correlation %.4f ; Dice>0.5 %.4f ; frac>0.5 A %.4f B %.4f' % (A_, B_, B_, tag, f.sum(), np.corrcoef(a, b)[0, 1], 2 * ((a > .5) & (b > .5)).sum() / max(1, (a > .5).sum() + (b > .5).sum()), (a > .5).mean(), (b > .5).mean()))
np.savez_compressed(B + 'keep/transported_%s_on_%s_%s.npz' % (A_, B_, tag), array=t.astype(np.float16))
if len(sys.argv) > 4:
    S = json.load(open(sys.argv[4])); loc = Locator(PB, VB, 2); lab, n = ndi.label(mA > .5); sl = ndi.find_objects(lab); out = []
    labB, nB = ndi.label(mB > .5)
    for s in S:
        y0, y1, x0, x1 = s['box']; ids = [i + 1 for i, bb in enumerate(sl) if bb[0].start >= y0 and bb[0].stop <= y1 and bb[1].start >= x0 and bb[1].stop <= x1 and (lab[bb] == i + 1).sum() >= 400]
        m = np.isin(lab, ids); ys, xs = np.nonzero(m); k = slice(None, None, 7); by, bx, d = loc.locate(PA[:, ys[k], xs[k]].T); ok = d < 4
        if ok.sum() < 20: print('sign', s['n'], 'NOT FOUND on', B_); continue
        # marks of B touched by the transferred pixels
        idb = np.unique(labB[by[ok], bx[ok]]); idb = idb[idb > 0]; mb = np.isin(labB, idb); 
        if not mb.any(): print('sign', s['n'], 'no mark > 0.5 on', B_); continue
        yy, xx = np.nonzero(mb); pad = 30; box = [int(yy.min()) - pad, int(yy.max()) + 1 + pad, int(xx.min()) - pad, int(xx.max()) + 1 + pad]
        # Dice at the same 3D points inside the transferred box
        bm = np.zeros(VB.shape, bool); bm[max(0, box[0]):box[1], max(0, box[2]):box[3]] = True; ff = f & bm; da = (t > .5) & ff; db = (mB > .5) & ff
        print('sign %2d : %d px on A -> box on %s %s ; found %.0f %% ; px>0.5 A %d B %d ; Dice %.3f' % (s['n'], m.sum(), B_, box, 100 * ok.mean(), da.sum() * 4, db.sum() * 4, 2 * (da & db).sum() / max(1, da.sum() + db.sum())))
        out.append(dict(s, box=box))
    json.dump(out, open(sys.argv[5], 'w'), indent=1)
