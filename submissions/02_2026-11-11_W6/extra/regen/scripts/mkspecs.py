"""mkspecs.py : specs of the submission image and of its controls (same mesh, same window, same tone, same annotations)."""
import json, os, sys
sys.dont_write_bytecode = True
B = '/workdir/pommeret/ink0306/prix_out/fable0358_finale/'; NAME = 'PHerc0358_siteB_W6'
z = json.load(open(B + 'private/W6_signs_zone.json'))['zone']
common = dict(mesh=B + 'surfaces/%s.tifxyz' % NAME, stack=B + 'keep/W6_stack.npy', signs_zone=B + 'private/W6_signs_zone.json', lo=0.20, hi=0.70, pad=100,
              reference_map=B + 'maps/W6_cons_rv3tta.npz', ct_planes=[1, 2], show_numbers=list(range(1, 12)),
              subtitle='Volume 20250821151737 (9.362 µm per voxel, 113 keV), crumpled core of the scroll, native XYZ ≈ (2722, 3362, 10323).  One image pixel = one voxel on the mesh.')
F_SURF = ('Surface: one air-exposed face of one papyrus lamella, followed in the CT alone (no ink information enters the geometry), fold on its left unrolled, holes and margins '
          'filled by following the same lamella, flattened in one piece (flatboi / SLIM) and snapped on the measured air-papyrus interface. In the outlined area the mesh is '
          'isometric within ±10 %% on %.1f %% of its 75-µm cells (±20 %% on %.2f %%). Grey-blue: no surface.') % (100 * (1 - z['metric_cells_8px']['frac_outside_10pct']), 100 * (1 - z['metric_cells_8px']['frac_outside_20pct']))
F_ZONE = ('Outlined area (green): a single convex hexagon of %.2f cm², measured in 3D on the mesh (pixels of the hexagon that lie off the mesh are counted at their nominal size). '
          'It contains the eleven numbered signs whole, with at least %.2f mm between any of them and the outline.') % (z['area3d_cm2'], min(z['min_distance_sign_to_outline_mm'][str(k)] for k in range(1, 12)))
F_ANN = ('Nothing in the panels is drawn, restored or completed by hand: grey values are the model output; rectangles (rows), brackets (sign sizes), the outline and the 1 cm bar '
         '(10 mm measured in 3D along the mesh) are computed, and every annotation line is interrupted wherever it would come within 6 pixels of a mark of the prediction.')
specs = {
 NAME: dict(common, map=B + 'maps/W6_cons_rv3tta.npz', out=B + 'soumission_W6/final/%s.png' % NAME, panel_b=True,
            title='PHerc0358 — mesh %s.tifxyz — First Letters Prize' % NAME,
            panel_titles=['A.  Ink prediction: Reader V3 (public model, used frozen: no training, no tuning), mean of 4 passes; linear tone 0.20 (white) to 0.70 (black)',
                          'B.  Same window, CT 1–2 voxels under the surface of the mesh (papyrus fibres visible); prediction of panel A overlaid in red'],
            footer=[F_ZONE, F_SURF, F_ANN]),
}
ctl = [('control_reversed_depth_order', 'W6_rv3_o+00_forward', 'CONTROL: CT planes in reversed depth order'),
       ('control_permuted_planes', 'W6_rv3_o+00_reverse_shuffle', 'CONTROL: CT planes in random order'),
       ('single_pass', 'W6_rv3_o+00_reverse', 'single pass, for comparison with the controls')]
for tag, mp, ttl in ctl:
    specs[NAME + '__' + tag] = dict(common, map=B + 'maps/%s.npz' % mp, out=B + 'soumission_W6/final/controls/%s__%s.png' % (NAME, tag), panel_b=False,
                                    title='PHerc0358 — mesh %s.tifxyz — %s' % (NAME, ttl),
                                    panel_titles=['Reader V3, single pass on the same 17 CT planes; same mesh, same window, same tone (0.20 white to 0.70 black); brackets and rectangles are those of the submitted image'],
                                    footer=['Same mesh, window, tone and annotations as the submitted image %s.png. The brackets show where the signs are in the submitted image.' % NAME])
os.makedirs(B + 'specs', exist_ok=True)
for k, v in specs.items(): json.dump(v, open(B + 'specs/%s.json' % k, 'w'), indent=1, ensure_ascii=False)
print(list(specs))
