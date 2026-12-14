"""x_mkspecs.py TAG NAME : specs of the examination image (First Letters format) on the final joined mesh and of its controls
(same mesh, same window, same tone, same annotations). Adapted from mkspecs.py of fable0358_finale."""
import json, os, sys
sys.dont_write_bytecode = True
B = '/workdir/pommeret/ink0306/prix_out/fable0358_flanc2/'; TAG, NAME = sys.argv[1], sys.argv[2]
sz = json.load(open(B + 'private/%s_signs_zone.json' % TAG)); z = sz['zone']; EXTRA = os.environ.get('ZONE_NOTE', '')
num = [s['n'] for s in sz['signs'] if s.get('numbered', True) and s.get('in_zone', True)]; flank = [s['n'] for s in sz['signs'] if s.get('numbered', True) and s['patch'] != 'W5']
unn = [s for s in sz['signs'] if not s.get('numbered', True) and s.get('in_zone', True)]
words = {4: 'upright rectangle (25.65 × 15.50 mm)', 6: 'hexagon', 8: 'octagon', 10: 'decagon'}
common = dict(mesh=B + 'surfaces/%s.tifxyz' % NAME, stack=B + 'keep/%s_stack.npy' % TAG, signs_zone=B + 'private/%s_signs_zone.json' % TAG, lo=0.20, hi=0.70, pad=110, row_pad=60,
              reference_map=B + 'maps/%s_cons_rv3tta.npz' % TAG, ct_planes=[1, 2], show_numbers=num,
              subtitle='Volume 20250821151737 (9.362 µm per voxel, 113 keV), crumpled core of the scroll, native XYZ ≈ (2600, 4100, 9900).  One image pixel = one voxel on the mesh.  '
                       'Examination image, not a submission: the letters of this area have not all been confirmed by blind reading.')
F_ZONE = ('Outlined area (green): a single %s of %.2f cm², measured in 3D on the mesh (pixels of the polygon that lie off the mesh are counted at their nominal size). '
          'It contains the %d numbered signs whole%s, with at least %.2f mm between any of them and the outline. ' + EXTRA + 'Rows are numbered as on the whole sheet: row 1 lies above the area.') % (
          words.get(z['n_vertices'], 'polygon of %d sides' % z['n_vertices']), z['area3d_cm2'], len(num), (' and the unnumbered mark at the left end of row %d' % unn[0]['row']) if len(unn) == 1 else (' and two unnumbered marks (the one at the left end of row 2 and a small dot at the foot of row 4)' if len(unn) == 2 else ''),
          min(list(z['min_distance_sign_to_outline_mm'].values()) + [z.get('outline_to_nearest_enclosed_sign_mm', 9)]))
F_SURF = ('Surface: one air-exposed face of one papyrus lamella, followed in the CT alone (no ink information enters the geometry). The sheet is folded on the left: sign%s %s lie%s on the upper limb '
          'of the fold, the other signs on its lower limb. The two limbs are flattened together under one more condition, the continuity of the horizontal papyrus fibres: their direction is measured in the CT '
          'under the face, away from the ink, and they are horizontal lines of this chart on both limbs. Where the hinge of the fold was not measured (row 4, right of sign %s) the mesh has no surface. '
          'In the outlined area the mesh is isometric within ±10 %% on %.1f %% of its 75-µm cells (±20 %% on %.2f %%); the patches that cannot be flattened (crumpled hinge) are removed from the mesh. '
          'Grey-blue: no surface.') % ('s' if len(flank) > 1 else '', ' and '.join(str(n) for n in flank), '' if len(flank) > 1 else 's', flank[-1] if flank else '-',
                                       100 * (1 - z['metric_cells_8px']['frac_outside_10pct']), 100 * (1 - z['metric_cells_8px']['frac_outside_20pct']))
F_ANN = ('Nothing in the panels is drawn, restored or completed by hand: grey values are the model output; rectangles (rows), brackets (sign sizes), the outline and the 1 cm bar '
         '(10 mm measured in 3D along the mesh) are computed, and every annotation line is interrupted wherever it would come within 6 pixels of a mark of the prediction.')
specs = {
 NAME: dict(common, map=B + 'maps/%s_cons_rv3tta.npz' % TAG, out=B + 'examen/%s.png' % NAME, panel_b=True,
            title='PHerc0358 — mesh %s.tifxyz — examination image in the First Letters Prize format' % NAME,
            panel_titles=['A.  Ink prediction: Reader V3 (public model, used frozen: no training, no tuning), mean of 4 passes; linear tone 0.20 (white) to 0.70 (black)',
                          'B.  Same window, CT 1–2 voxels under the surface of the mesh (papyrus fibres visible); prediction of panel A overlaid in red'],
            footer=[F_ZONE, F_SURF, F_ANN]),
}
ctl = [('control_reversed_depth_order', '%s_rv3_o+00_forward' % TAG, 'CONTROL: CT planes in reversed depth order', 'Reader V3, single pass on the same 17 CT planes'),
       ('control_permuted_planes', '%s_rv3_o+00_reverse_shuffle' % TAG, 'CONTROL: CT planes in random order', 'Reader V3, single pass on the same 17 CT planes'),
       ('control_reversed_depth_order_mean_of_4', '%s_cons_rv3tta_FORWARD' % TAG, 'CONTROL: CT planes in reversed depth order, mean of 4 passes', 'Reader V3, mean of 4 passes (same averaging as the examination image)'),
       ('single_pass', '%s_rv3_o+00_reverse' % TAG, 'single pass, for comparison with the controls', 'Reader V3, single pass on the same 17 CT planes')]
for tag, mp, ttl, pt in ctl:
    if not os.path.exists(B + 'maps/%s.npz' % mp): print('missing map', mp); continue
    specs[NAME + '__' + tag] = dict(common, map=B + 'maps/%s.npz' % mp, out=B + 'examen/controls/%s__%s.png' % (NAME, tag), panel_b=False,
                                    title='PHerc0358 — mesh %s.tifxyz — %s' % (NAME, ttl), subtitle=common['subtitle'].split('  Examination')[0],
                                    panel_titles=[pt + '; same mesh, same window, same tone (0.20 white to 0.70 black); brackets and rectangles are those of the examination image'],
                                    footer=['Same mesh, window, tone and annotations as the examination image %s.png. The brackets show where the signs are in that image.' % NAME])
os.makedirs(B + 'specs', exist_ok=True); os.makedirs(B + 'examen/controls', exist_ok=True)
for k, v in specs.items(): json.dump(v, open(B + 'specs/%s.json' % k, 'w'), indent=1, ensure_ascii=False)
print(list(specs))
