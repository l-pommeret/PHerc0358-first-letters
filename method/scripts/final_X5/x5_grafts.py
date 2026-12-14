"""x5_grafts.py TAG GEOM [X3|none] : numbers on the two grafted places of the final mesh (former plate under the bar of row 2 / in row 3; bottom of the fold at row 4):
measured interface, air gap (from the 25-plane stack of the mesh: planes above the face darker than 92), responses of every reader and control, marks of the consensus,
row 3 and row 4 sliced along the rows.  Writes private/TAG_grafts.json and keep/TAG_derived.npz (air gap, exposed, graft masks on the mesh chart)."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from xlib import *
TAG, SN = sys.argv[1], sys.argv[2]; P, N, valid = geom(TAG); H, W = valid.shape; g = np.load(B + 'keep/%s_geom.npz' % SN); MM2 = MM ** 2
support = g['support'][:H, :W] & valid; graft = g['graft'][:H, :W] & valid; plate = g['plate'][:H, :W] & valid; g4 = (g['graft4'][:H, :W] & valid) if 'graft4' in g.files else np.zeros((H, W), bool); band = (g['band4'][:H, :W] & valid) if 'band4' in g.files else np.zeros((H, W), bool)
lab1 = g['graft_label'][:H, :W]; lab4 = g['graft4_label'][:H, :W] if 'graft4_label' in g.files else np.zeros((H, W), np.uint8)
# measured interface and air gap re-measured on the stack rendered from the mesh (plane 12 = mesh; index increases into the papyrus)
st = np.load(B + 'keep/%s_stack.npy' % TAG, mmap_mode='r'); G = np.stack([ndi.gaussian_filter(np.asarray(st[k], np.float32), 1.5) for k in range(0, 16)]); air = G < 92.0
kc = np.full((H, W), -1, np.int8); best = np.full((H, W), 99, np.int8)
for k in range(9, 16):                                   # crossing air -> papyrus nearest to the mesh plane (two air planes before it, as in snaplib.crossings)
    c_ = (G[k - 1] < 100) & (G[k] >= 100) & air[k - 1] & air[k - 2]; d_ = abs(k - 12); upd = c_ & (d_ < best); kc[upd] = k; best[upd] = d_
cross = kc >= 0; gap = np.zeros((H, W), np.uint8); run = cross.copy(); kk = np.where(cross, kc, 12).astype(np.int64)
for j in range(1, 13): idx = np.clip(kk - j, 0, 15); run &= np.take_along_axis(air, idx[None], 0)[0] & (kk - j >= 0); gap += run
gap = np.where(valid, gap, 0); meas = cross & valid; exposed = meas & (gap >= 3); del G, air
np.savez_compressed(B + 'keep/%s_derived.npz' % TAG, air_gap=gap, measured=meas, exposed=exposed, graft=graft, plate=plate, graft4=g4, band4=band)
names = [('consensus', 'cons_rv3tta'), ('single', 'rv3_o+00_reverse'), ('min5', 'min5_rv3'), ('tube', 'tube_o+00_reverse'), ('u3d', 'u3d_o+00_reverse'), ('trace', 'trace_o+00_reverse'),
         ('reversed', 'rv3_o+00_forward'), ('reversed x4', 'cons_rv3tta_FORWARD'), ('shuffled', 'rv3_o+00_reverse_shuffle'), ('tube reversed', 'tube_o+00_forward'), ('u3d reversed', 'u3d_o+00_forward'), ('trace reversed', 'trace_o+00_forward')]
maps = {k: np.nan_to_num(L('%s_%s' % (TAG, t)), nan=0.0)[:H, :W] for k, t in names if os.path.exists(B + 'maps/%s_%s.npz' % (TAG, t))}; cons = maps['consensus']
sz = json.load(open(B + 'private/%s_signs_zone.json' % TAG)); from metriclib import polygon_mask, cells, summary, cellmask
zone = polygon_mask((H, W), np.array(sz['zone']['vertices_yx'])); c8 = cells(P, valid, 8, 2.0)
regions = {'zone': zone & valid, 'former plate (graft 1 core)': plate, 'graft 1 (plate + collar + small holes)': graft, 'row-4 band (graft 2 core)': band, 'graft 2 (band + collar)': g4,
           'graft 1 in the zone': graft & zone, 'graft 2 in the zone': g4 & zone, 'zone outside the grafts': zone & valid & ~graft & ~g4, 'whole mesh': valid}
res = dict(regions={}, marks=[], rows={})
for nm, m in regions.items():
    if m.sum() == 0: continue
    r = dict(mm2=round(float(m.sum() * MM2), 2), measured=round(float(meas[m].mean()), 3), exposed_air_gap_ge_3=round(float(exposed[m].mean()), 3), geometry_support=round(float(support[m].mean()), 3))
    r['frac_gt_0p5'] = {k: round(float((v[m] > .5).mean()), 5) for k, v in maps.items()}; r['max'] = {k: round(float(v[m].max()), 3) for k, v in maps.items()}
    r['metric_cells_8px'] = {k: v for k, v in summary(c8, cellmask(m, 8)).items() if k in ('cells', 'frac_outside_10pct', 'frac_outside_20pct')}; res['regions'][nm] = r
    print('%-40s %7.2f mm2 measured %.2f exposed %.2f | >0.5: %s | cells out 10%%/20%%: %s / %s' % (nm, r['mm2'], r['measured'], r['exposed_air_gap_ge_3'], {k: round(100 * v, 2) for k, v in r['frac_gt_0p5'].items()}, r['metric_cells_8px'].get('frac_outside_10pct'), r['metric_cells_8px'].get('frac_outside_20pct')))
res['zone_without_surface_mm2'] = round(float((zone & ~valid).sum() * MM2), 3); lz, nz = ndi.label(zone & ~valid); res['zone_holes'] = [dict(mm2=round(float((lz[s_] == i + 1).sum() * MM2), 3), y=[int(s_[0].start), int(s_[0].stop)], x=[int(s_[1].start), int(s_[1].stop)]) for i, s_ in enumerate(ndi.find_objects(lz)) if (lz[s_] == i + 1).sum() * MM2 > 0.02]
print('zone: %.2f mm2 nominal, without surface %.3f mm2 :' % (zone.sum() * MM2, res['zone_without_surface_mm2']), res['zone_holes'])
# marks of the consensus in or touching the grafts (core above 0.5 of at least 0.05 mm2), halo above 0.42
lb, n = ndi.label(cons > 0.5); lh, nh = ndi.label(cons > 0.42); near = ndi.binary_dilation(graft | g4, iterations=6)
for i, sl in enumerate(ndi.find_objects(lb)):
    core = lb[sl] == i + 1
    if core.sum() * MM2 < 0.05 or not (core & near[sl]).any(): continue
    full = np.zeros((H, W), bool); full[sl] = core; hid = np.unique(lh[full]); hid = hid[hid > 0]; halo = np.isin(lh, hid); ys, xs = np.nonzero(halo); yc, xc = np.nonzero(full)
    xyz = [round(float(P[k][full].mean())) for k in (2, 1, 0)]
    res['marks'].append(dict(core_mm2=round(float(core.sum() * MM2), 3), core_box_yx=[int(yc.min()), int(yc.max()), int(xc.min()), int(xc.max())], halo_box_yx=[int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())], halo_mm=[round((ys.max() - ys.min()) * MM, 2), round((xs.max() - xs.min()) * MM, 2)],
                             xyz=xyz, in_graft1=round(float(graft[full].mean()), 2), in_graft2=round(float(g4[full].mean()), 2), max=round(float(cons[full].max()), 3), mean_core={k: round(float(v[full].mean()), 3) for k, v in maps.items()},
                             controls_max_in_halo={k: round(float(maps[k][halo].max()), 3) for k in ('reversed', 'reversed x4', 'shuffled') if k in maps}, measured=round(float(meas[halo].mean()), 2), exposed=round(float(exposed[halo].mean()), 2), air_gap_median=float(np.median(gap[halo]))))
for mk in res['marks']: print('mark', json.dumps(mk))
# rows 3 and 4 sliced every 0.5 mm between the sign of the flank and the first sign of the lower limb
S = {s['n']: s for s in sz['signs']}
def rowtable(nl, nr, key):
    a, b = S[nl], S[nr]; y0 = min(a['box05'][0], b['box05'][0]); y1 = max(a['box05'][1], b['box05'][1]); x0 = a['box05'][3]; x1 = b['box05'][2]; stp = int(round(0.5 / MM)); rows = []
    for x in range(x0, x1, stp):
        sl = (slice(y0, y1), slice(x, min(x + stp, x1))); v_ = valid[sl]; rows.append(dict(mm_from_left_sign=round((x - x0) * MM, 2), on_mesh=round(float(v_.mean()), 2), measured=round(float(meas[sl].mean()), 2), exposed=round(float(exposed[sl].mean()), 2),
                         graft1=round(float(graft[sl].mean()), 2), graft2=round(float(g4[sl].mean()), 2), max=round(float(cons[sl].max()), 2), frac_gt_0p42=round(float((cons[sl] > .42).mean()), 3), frac_gt_0p5=round(float((cons[sl] > .5).mean()), 3),
                         max_reversed=round(float(maps['reversed'][sl].max()), 2), max_shuffled=round(float(maps['shuffled'][sl].max()), 2)))
    res['rows'][key] = dict(band_y=[int(y0), int(y1)], x=[int(x0), int(x1)], gap_mm=round((x1 - x0) * MM, 2), slices=rows); print(key, 'band y %d-%d, from x %d to %d (%.2f mm)' % (y0, y1, x0, x1, (x1 - x0) * MM))
    for r in rows: print('   ', r)
rowtable(6, 7, 'row 3, from sign 6 (flank) to sign 7 (dotted stroke)'); rowtable(10, 11, 'row 4, from sign 10 (flank) to sign 11')
json.dump(res, open(B + 'private/%s_grafts.json' % TAG, 'w'), indent=1); print('GRAFTS_DONE')
