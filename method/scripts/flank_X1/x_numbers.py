"""x_numbers.py TAG NAME : compact print of the numbers of the final image (signs, zone, evidence), for the report."""
import sys, json
B = '/workdir/pommeret/ink0306/prix_out/fable0358_flanc/'; TAG, NAME = sys.argv[1], sys.argv[2]
sz = json.load(open(B + 'private/%s_signs_zone.json' % TAG)); z = sz['zone']
print('== ZONE'); print({k: v for k, v in z.items() if not k.startswith('metric') and k not in ('vertices_xyz',)})
for k in ('metric_cells_8px', 'metric_mesh_quads_4px', 'metric_cells_8px_W5', 'metric_cells_8px_flank', 'metric_cells_8px_hinge'):
    m = z[k]; print(' ', k, {kk: m.get(kk) for kk in ('cells', 'nominal_mm2', 'area3d_mm2', 'frac_outside_20pct', 'frac_outside_10pct', 'stretch_along_rows_q1_5_50_95_99', 'stretch_along_columns_q1_5_50_95_99', 'shear_deg_q50_90_99')})
print('hull', sz['hull_nominal_cm2']); print('rectangles', sz['rectangles']); w = sz['whole_surface_metric_cells_8px']; print('whole', {kk: w.get(kk) for kk in ('cells', 'nominal_mm2', 'area3d_mm2', 'frac_outside_20pct', 'frac_outside_10pct')}, sz['whole_surface_on_measured_interface'])
print('== SIGNS')
for s in sz['signs']: print(s['n'], 'row', s['row'], 'comps', s['components'], 'box05', s['box05'], '%d x %d px' % (s['height_px'], s['width_px']), '%.2f x %.2f mm' % (s['height_mm'], s['width_mm']), 'xyz', s['xyz_centre'], 'rv3 %.2f' % s['mean_response'], 'meas %.2f' % s['on_measured_interface'], s['patch'], s['share_W5_flank_hinge'], 'out10', s['stretch_out10'], 'mm2', s['ink_mm2'])
try: ev = json.load(open(B + 'private/%s_evidence.json' % TAG))
except Exception as e: print('no evidence', e); sys.exit()
print('== EVIDENCE signs')
keys = ['consensus (4 passes)', 'Reader V3 reversed order', 'consensus of 4 reversed-order passes', 'Reader V3 permuted planes', 'tube384', 'u3d256', 'TRACE', 'Reader V3 minimum over 5 depths', 'frac>0.5 reversed order', 'frac>0.5 permuted', 'dice with W6', 'dice with WL', 'covered by W6', 'covered by WL', 'distance_to_no_surface_mm', 'on_measured_interface']
for r in ev['signs']: print(r['n'], r['patch'], ' | '.join('%s %s' % (k.replace('Reader V3 ', '').replace('consensus', 'cons')[:22], r.get(k)) for k in keys))
print('== EVIDENCE zones')
zk = ['mm2', 'consensus (4 passes)', 'Reader V3 single', 'Reader V3 reversed order', 'consensus of 4 reversed-order passes', 'Reader V3 permuted planes', 'tube384', 'tube384 reversed', 'u3d256', 'u3d256 reversed', 'TRACE', 'TRACE reversed', 'Reader V3 minimum over 5 depths', 'max consensus (4 passes)', 'max Reader V3 reversed order']
for k, v in ev['zones'].items(): print('%-45s' % k, ' | '.join('%s %s' % (kk.replace('Reader V3 ', '')[:20], v.get(kk)) for kk in zk))
print('== NOTES'); [print(k, v) for k, v in ev['notes'].items()]
print('== ROWS'); [print(k, v) for k, v in ev['rows'].items()]; print('pitch', ev['row_pitch_mm']); print('== FIBRES'); [print(k, v) for k, v in ev['fibres'].items()]
im = json.load(open(B + 'examen/%s.json' % NAME)); print('== IMAGE', {k: im[k] for k in ('image_px', 'window_chart_px_y0_y1_x0_x1', 'window_mm', 'bar_px', 'bar_mm_3d', 'annotation_px_removed_near_ink', 'annotation_px_over_ink_gt_0p5')}); print('rows', im['rows'])
