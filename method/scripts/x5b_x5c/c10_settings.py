"""c10_settings.py : the corrected blocks of X5b under three settings of the face following (CT threshold 100 / tolerance 0.7 ; threshold 100 / tolerance 0.5 ; threshold 85 / tolerance 0.7).
For each corrected block (keep/COR_hs.npz : block label, weight > 0.5, bay excluded): share of the block reached by the followed face, its depth relative to X5 (q10/50/90),
share of the reached pixels where the 12 seeds agree within 1 voxel, share within 3 voxels of the shift applied in X5b, share within 1.5 voxels of X5 (= the face would be the mesh of X5).
-> private/corrected_blocks_three_settings.json   (same table as the one computed before block 19 was dropped: v3/corrected_blocks_three_settings_with_block19.json)"""
import numpy as np, json, sys
sys.dont_write_bytecode = True
C = np.load('keep/COR_hs.npz'); hs = C['hs']; w = C['w']; blab = C['blab']; bay = C['bay']; cb = json.load(open('private/correction_blocks.json'))
names = {0: 'block of sign 6', 10: 'far flank (10)', 11: 'under row 4 (11)', 19: 'small block at the plate edge (19)'}; out = {}
for tag, f in (('threshold 100, tolerance 0.7', 'keep/DEV_100.npz'), ('threshold 100, tolerance 0.5', 'keep/DEV_100s.npz'), ('threshold 85, tolerance 0.7', 'keep/DEV_85.npz')):
    D = np.load(f); hc = D['hc'].astype(np.float32); sp = D['spread'].astype(np.float32); out[tag] = {}
    for n_, c in enumerate(cb):
        m = (blab == n_ + 1) & (w > 0.5) & ~bay; r = m & np.isfinite(hc)
        out[tag][names.get(c['block'], 'block %d' % c['block'])] = dict(reached=round(float(r.sum() / m.sum()), 2), depth_q10_50_90=[round(float(x), 1) for x in np.percentile(hc[r], [10, 50, 90])] if r.any() else None,
            seeds_agree_within_1=round(float((sp[r] < 1.0).mean()), 2) if r.any() else None, within_3_of_X5b_surface=round(float((np.abs(hc - hs)[r] < 3).mean()), 2) if r.any() else None, within_1p5_of_X5=round(float((np.abs(hc[r]) < 1.5).mean()), 2) if r.any() else None)
        print(tag, '|', names.get(c['block']), out[tag][names.get(c['block'], 'block %d' % c['block'])])
json.dump(out, open('private/corrected_blocks_three_settings.json', 'w'), indent=1)
