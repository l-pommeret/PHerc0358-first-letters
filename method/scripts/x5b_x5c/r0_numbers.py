"""r0_numbers.py : the numbers quoted in the report, gathered from the JSON tables of private/ (nothing is computed here)."""
import json, numpy as np, os
B = '/dev/shm/pommeret_fable0358_x5b/'; J = lambda f: json.load(open(B + 'private/' + f))
au = J('mesh_X5b_audit.json'); c = au['correction']; print('MESH', {k: au[k] for k in ('valid_nodes', 'quads', 'nominal_mm2', 'area3d_mm2', 'frac_edges_outside_20pct', 'frac_edges_outside_10pct', 'frac_edges_outside_5pct', 'nodes_identical_to_X5_bitwise', 'nodes_changed_position', 'nodes_new', 'nodes_removed')}); print('  correction', json.dumps(c))
print('BLOCKS', json.dumps(J('correction_blocks.json')))
z = J('XK_signs_zone.json')['zone']; print('ZONE', {k: z[k] for k in ('vertices_yx', 'area3d_cm2', 'nominal_cm2', 'area3d_on_mesh_cm2', 'pixels_without_surface', 'on_mesh_fraction', 'margin_mm', 'outline_to_nearest_enclosed_sign_mm', 'outline_to_nearest_other_mark_mm', 'on_measured_interface', 'share_W5_flank_hinge', 'convex_hull_of_marks_cm2')}); print('  metric', {k: z['metric_cells_8px'][k] for k in ('cells', 'frac_outside_20pct', 'frac_outside_10pct')}, 'flank', {k: z['metric_cells_8px_flank'][k] for k in ('cells', 'frac_outside_20pct', 'frac_outside_10pct')})
print('  rect', J('XK_signs_zone.json')['rectangles'][1])
for s in J('XK_signs_zone.json')['signs']:
    if s['n'] in (6, 10): print('  sign', s['n'], {k: s[k] for k in ('box05', 'height_mm', 'width_mm', 'ink_mm2', 'mean_response', 'on_measured_interface', 'stretch_out10', 'xyz_centre')})
if os.path.exists(B + 'private/zone_comparison_X5_X5b.json'): print('ZONECMP', json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ('metric_cells_8px', 'signs_whole_inside', 'vertices_yx')} for k, v in J('zone_comparison_X5_X5b.json').items()}))
d = J('X5b_vs_X5_signs_and_controls.json'); print('SIGNS'); 
for n, r in d['signs'].items(): print('  ', n, 'image %.2f->%.2f dice %.3f | min5 %.2f->%.2f | tube %.2f->%.2f | u3d %.2f->%.2f | TRACE %.2f->%.2f | ctl rev %.4f (max %.2f) perm %.4f (max %.2f) rev4 %.4f' % (r['image']['X5_mm2'], r['image']['X5b_mm2'], r['image']['dice'], r['min5']['X5_mm2'], r['min5']['X5b_mm2'], r['tube384']['X5_mm2'], r['tube384']['X5b_mm2'], r['u3d256']['X5_mm2'], r['u3d256']['X5b_mm2'], r['TRACE']['X5_mm2'], r['TRACE']['X5b_mm2'], r['controls_in_mark_X5b']['reversed']['share_gt05'], r['controls_in_mark_X5b']['reversed']['max'], r['controls_in_mark_X5b']['permuted']['share_gt05'], r['controls_in_mark_X5b']['permuted']['max'], r['controls_in_mark_X5b']['reversed_mean4']['share_gt05']))
print('ZONEMAPS'); 
for k, v in d['zone'].items(): print('  ', k, v)
print('FAR', d['far'])
s6 = J('sign6_on_X5b_parts_table.json'); print('S6 official vs mine', s6['official_stack_vs_mine']); print('  whole', json.dumps(s6['whole_mark']))
for p in ('lobe', 'jonction', 'bras_droit', 'hampe', 'pied'): print('  ', p, json.dumps(s6[p]['area_gt05_mm2']), 'max', s6[p]['max_X5b'], 'depth', json.dumps(s6[p]['mean_response_in_mark_by_depth']), 'ctlmax', s6[p]['controls_max'], 'ctl', json.dumps(s6[p]['controls_area_gt05_mm2']))
print('VC', json.dumps(J('vc_render_check_X5b.json')))
print('CLOSURE'); 
for r in J('closure_corrected_blocks.json'): print('  ', json.dumps(r))
print('SETTINGS', json.dumps(J('corrected_blocks_three_settings.json')))
im = json.load(open(B + 'examen/PHerc0358_siteB_X5b.json')); print('IMAGE', {k: im[k] for k in ('image_px', 'window_chart_px_y0_y1_x0_x1', 'window_mm', 'bar_px', 'bar_mm_3d', 'annotation_px_over_ink_gt_0p5')}, im['rows']); print('  sign 6 dims', [s for s in im['signs'] if s['n'] in (6, 10)])
