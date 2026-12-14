"""z1_mkspecs_c.py : specifications of the image of X5c in the format of the submission image (same script make_exam_image.py, same window, same tone, same kinds of annotations),
of its control images and of the images of the three other frozen readers and their reversed-order controls.  Same as z1_mkspecs.py (X5b), with the footer of X5c."""
import json, copy, os, sys
sys.dont_write_bytecode = True
B = '/dev/shm/pommeret_fable0358_x5b/x5c/'; B0 = '/dev/shm/pommeret_fable0358_x5b/'; NAME = 'PHerc0358_siteB_X5c'; T = 'XK'
base = json.load(open('/workdir/pommeret/ink0306/prix_out/fable0358_x5/specs/PHerc0358_siteB_X5.json')); sub = json.load(open('/workdir/pommeret/pherc0358-first-letters/soumission/final/PHerc0358_siteB_X5.json'))
sz = json.load(open(B + 'private/XK_signs_zone.json')); z = sz['zone']; au = json.load(open(B + 'private/mesh_X5c_audit.json')); aub = json.load(open(B0 + 'private/mesh_X5b_audit.json')); cb = json.load(open(B + 'private/correction_blocks.json')); gr = json.load(open('/workdir/pommeret/ink0306/prix_out/fable0358_x5/private/XJ_grafts.json'))['regions']
num = [s['n'] for s in sz['signs'] if s.get('numbered', True) and s.get('in_zone', True)]
s = copy.deepcopy(base); s.update(mesh=B + 'surfaces/%s.tifxyz' % NAME, stack=B + 'keep/XK_stack.npy', signs_zone=B + 'private/XK_signs_zone.json', map=B + 'maps/XK_cons_rv3tta.npz', reference_map=B + 'maps/XK_cons_rv3tta.npz', show_numbers=num,
                                 window=sub['window_chart_px_y0_y1_x0_x1'], out=B + 'examen/%s.png' % NAME)
s['title'] = 'PHerc0358 — mesh %s.tifxyz — First Letters Prize submission image' % NAME
s['subtitle'] = base['subtitle'].split('  Examination')[0]
F_ZONE = ('Outlined area (green): a single octagon of %.2f cm², measured in 3D on the mesh (pixels of the polygon that lie off the mesh are counted at their nominal size). It contains the %d numbered signs whole and two unnumbered marks '
          '(the one at the left end of row 2 and a small dot at the foot of row 4), with at least %.2f mm between any of them and the outline. Rows are numbered as on the whole sheet: row 1 lies above the area.') % (z['area3d_cm2'], len(num), min(list(z['min_distance_sign_to_outline_mm'].values()) + [z['outline_to_nearest_enclosed_sign_mm']]))
C = {c_['block']: c_ for c_ in cb}; b6 = C[0]; bay_mm2 = aub['nodes_new'] * (4 * 9.362e-3) ** 2; nident = au['nodes_identical_to_X5_bitwise']
F_SURF = ('Surface: one face of one papyrus lamella, followed in the CT alone (no ink information enters the geometry). The sheet is folded on the left: signs 6 and 10 lie on the upper limb of the fold, the other signs on its lower limb; the two limbs are '
          'flattened together with the horizontal papyrus fibres as horizontal lines of the chart. This mesh (X5c) is the mesh X5 of the first image with local corrections, each decided on the CT alone by tests that agree '
          '(the air→papyrus face followed by continuity from the twelve signs; the same face reached again from opposite sides of the block, or the neighbouring lamellae followed the same way, which keep their order; the dip of the CT layering carried across the border of the block): '
          '(a) under the lower-left part of sign 6 and in the interline below it (%.1f mm²) X5 crossed a steep bend without going down and ran on the lamella above: the mesh now lies on the followed face, %.0f to %.0f voxels deeper; '
          '(b) left of sign 6, %.1f mm² of the same face that X5 left without surface are added; '
          '(c) under the left end of the unnumbered mark at the left end of row 2, the lamella makes a narrow ridge (%.1f mm², %.0f to %.0f voxels high) that X5 cut through at its base: the mesh now follows the ridge; '
          '(d) outside the outlined area, three places where the same tests agree (%.1f mm² in all; one is a second ridge just left of the area, in row 2). '
          'These places were re-flattened locally (as rigid as possible on the 3-D triangles, held on X5 all around); %.0f %% of the mesh nodes are those of X5, bit for bit, and the twelve numbered signs keep their place and shape except sign 6. '
          'The two grafts of X5 are unchanged (under the bar of row 2 and in row 3 between signs 6 and 7, %.1f mm², interface measured on %.0f %%; bottom of the fold in row 4 right of sign 10, %.1f mm², measured on %.0f %%, shown stretched by about 19 %% along the rows). '
          'In the outlined area the mesh is isometric within ±10 %% on %.1f %% of its 75-µm cells (±20 %% on %.2f %%). Grey-blue: no surface.') % (
          b6['moved_mm2'], b6['shift_q10_50_90_max'][0], b6['shift_q10_50_90_max'][2], bay_mm2, C[33]['moved_mm2'], C[33]['shift_q10_50_90_max'][0], C[33]['shift_q10_50_90_max'][2], sum(c_['moved_mm2'] for k_, c_ in C.items() if k_ not in (0, 33)), 100 * nident / au['valid_nodes'],
          gr['former plate (graft 1 core)']['mm2'], 100 * gr['former plate (graft 1 core)']['measured'], gr['row-4 band (graft 2 core)']['mm2'], 100 * gr['row-4 band (graft 2 core)']['measured'],
          100 * (1 - z['metric_cells_8px']['frac_outside_10pct']), 100 * (1 - z['metric_cells_8px']['frac_outside_20pct']))
s['footer'] = [F_ZONE, F_SURF, base['footer'][2]]
specs = {NAME: s}
ctl = [('control_reversed_depth_order', 'XK_rv3_o+00_forward', 'CONTROL: CT planes in reversed depth order', 'Reader V3, single pass on the same 17 CT planes'),
       ('control_permuted_planes', 'XK_rv3_o+00_reverse_shuffle', 'CONTROL: CT planes in random order', 'Reader V3, single pass on the same 17 CT planes'),
       ('control_reversed_depth_order_mean_of_4', 'XK_cons_rv3tta_FORWARD', 'CONTROL: CT planes in reversed depth order, mean of 4 passes', 'Reader V3, mean of 4 passes (same averaging as the main image)'),
       ('single_pass', 'XK_rv3_o+00_reverse', 'single pass, for comparison with the controls', 'Reader V3, single pass on the same 17 CT planes'),
       ('reader_tube384', 'XK_tube_o+00_reverse', 'other frozen reader: tube384', 'tube384 (frozen), single pass'), ('reader_tube384_control_reversed_depth_order', 'XK_tube_o+00_forward', 'other frozen reader: tube384 — CONTROL: reversed depth order', 'tube384 (frozen), planes in reversed depth order'),
       ('reader_u3d256', 'XK_u3d_o+00_reverse', 'other frozen reader: u3d256', 'u3d256 (frozen), single pass'), ('reader_u3d256_control_reversed_depth_order', 'XK_u3d_o+00_forward', 'other frozen reader: u3d256 — CONTROL: reversed depth order', 'u3d256 (frozen), planes in reversed depth order'),
       ('reader_TRACE', 'XK_trace_o+00_reverse', 'other frozen reader: TRACE', 'TRACE (frozen), single pass'), ('reader_TRACE_control_reversed_depth_order', 'XK_trace_o+00_forward', 'other frozen reader: TRACE — CONTROL: reversed depth order', 'TRACE (frozen), planes in reversed depth order'),
       ('reader_v3_minimum_over_5_depths', 'XK_min5_rv3', 'Reader V3, minimum over five depths (−4 to +4 voxels)', 'Reader V3, minimum of the passes at −4, −2, 0, +2, +4 voxels')]
for tag, mp, ttl, pt in ctl:
    if not os.path.exists(B + 'maps/%s.npz' % mp): print('missing map', mp); continue
    d = 'controls' if ('control' in tag or tag == 'single_pass') else 'readers'
    c = copy.deepcopy(s); c.update(map=B + 'maps/%s.npz' % mp, out=B + 'examen/%s/%s__%s.png' % (d, NAME, tag), panel_b=False, title='PHerc0358 — mesh %s.tifxyz — %s' % (NAME, ttl),
                                   panel_titles=[pt + '; same mesh, same window, same tone (0.20 white to 0.70 black); brackets and rectangles are those of the main image'],
                                   footer=['Same mesh, window, tone and annotations as the image %s.png. The brackets show where the signs are in that image.' % NAME])
    specs[NAME + '__' + tag] = c
os.makedirs(B + 'specs', exist_ok=True); os.makedirs(B + 'examen/controls', exist_ok=True); os.makedirs(B + 'examen/readers', exist_ok=True)
for k, v in specs.items(): json.dump(v, open(B + 'specs/%s.json' % k, 'w'), indent=1, ensure_ascii=False)
print(list(specs)); print(F_SURF)
