"""c2_devmap.py TRFILE [OUTTAG] : where is the face followed from the signs, relative to the X5 mesh?  Whole chart.
For each pixel: number of seeds whose followed face reaches it, median depth hc over the seeds, spread (max - min).
Blocks = connected parts (after a 3-px closing) of |hc| > 3 voxels on the mesh, at least 0.15 mm2.  Writes keep/DEV<OUTTAG>.npz and private/deviation_blocks<OUTTAG>.json."""
import sys, json, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
MM2 = 9.362e-3 ** 2
T = np.load(sys.argv[1]); tag = sys.argv[2] if len(sys.argv) > 2 else ''
names = [k for k in T.files if k.startswith('h_')]; H = np.stack([T[k].astype(np.float32) for k in names]); ok = np.isfinite(H); n = ok.sum(0)
hc = np.nanmedian(np.where(ok, H, np.nan), 0); spread = np.where(n > 0, np.nanmax(np.where(ok, H, -np.inf), 0) - np.nanmin(np.where(ok, H, np.inf), 0), np.nan)
g = np.load('keep/A_chart.npz'); valid = g['valid']; M = np.load('/dev/shm/pommeret_fable0358_x5/keep/XJ_masks.npz'); zone = M['zone']; D = np.load('/dev/shm/pommeret_fable0358_x5/keep/XJ_derived.npz')
reach = n > 0; agree = reach & (spread < 1.0)
print('valid %.1f mm2 ; reached by at least one seed %.1f mm2 (%.1f %%) ; by all %d seeds %.1f mm2 ; seeds agree within 1 voxel on %.1f %% of the reached pixels' % (valid.sum() * MM2, reach.sum() * MM2, 100 * reach.sum() / valid.sum(), len(names), (n == len(names)).sum() * MM2, 100 * agree.sum() / reach.sum()))
for nm, m in (('whole chart', valid), ('zone', zone & valid)):
    r = reach & m; a = np.abs(hc[r])
    print('%s: reached %.1f %% ; |h| < 1.5: %.1f %% of reached ; 1.5-3: %.1f %% ; face more than 3 below X5: %.2f mm2 ; more than 3 above: %.2f mm2' % (nm, 100 * r.sum() / m.sum(), 100 * (a < 1.5).mean(), 100 * ((a >= 1.5) & (a <= 3)).mean(), (hc[r] > 3).sum() * MM2, (hc[r] < -3).sum() * MM2))
for k, nm in enumerate(names):
    r = ok[k] & zone; print('  seed', nm[2:], 'zone reached %.1f %% ; |h|<1.5 %.1f %% ; >3: %.2f mm2 ; <-3: %.2f mm2' % (100 * r.sum() / (zone & valid).sum(), 100 * (np.abs(H[k][r]) < 1.5).mean(), (H[k][r] > 3).sum() * MM2, (H[k][r] < -3).sum() * MM2))
dev = reach & (np.abs(hc) > 3); lab, nl = ndi.label(ndi.binary_closing(dev, iterations=3) & reach); blocks = []
for i, sl in enumerate(ndi.find_objects(lab)):
    m = lab[sl] == i + 1; a = m.sum() * MM2
    if a < 0.15: continue
    hh = hc[sl][m]; sp = spread[sl][m]; nn = n[sl][m]
    signs = [k for k in range(1, 15) if (M['soft%d' % k][sl] & m).any()]
    blocks.append(dict(y0=int(sl[0].start), y1=int(sl[0].stop), x0=int(sl[1].start), x1=int(sl[1].stop), mm2=round(float(a), 2), h_q10_50_90=[round(float(v), 1) for v in np.percentile(hh, [10, 50, 90])],
                       spread_q50_90=[round(float(v), 1) for v in np.percentile(sp, [50, 90])], seeds_median=float(np.median(nn)), in_zone=round(float(zone[sl][m].mean()), 2), touches_signs=signs,
                       in_plate_graft=round(float(D['graft'][sl][m].mean()), 2), in_row4_graft=round(float(D['graft4'][sl][m].mean()), 2)))
blocks.sort(key=lambda b: -b['mm2'])
for b in blocks: print(b)
print(len(blocks), 'blocks ; total %.1f mm2 ; in zone %.1f mm2' % (sum(b['mm2'] for b in blocks), sum(b['mm2'] * b['in_zone'] for b in blocks)))
np.savez_compressed('keep/DEV%s.npz' % tag, hc=hc.astype(np.float16), spread=spread.astype(np.float16), n=n.astype(np.uint8), lab=lab.astype(np.int32)); json.dump(blocks, open('private/deviation_blocks%s.json' % tag, 'w'), indent=1)
