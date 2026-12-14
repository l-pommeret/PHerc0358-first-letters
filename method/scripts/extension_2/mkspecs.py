"""mkspecs.py : JSON specifications of the global images (make_global_image.py)."""
import json, os, sys
T0 = '/dev/shm/pommeret_fable0358_geom'
zone = json.load(open('/workdir/pommeret/ink0306/prix_out/fable0358_x5b/sauve_shm/examen/PHerc0358_siteB_X5b.json'))['zone']['vertices_chart_yx']
rows = {'row -2*': -950, 'row -1*': -300, 'row 0*': 350, 'row 1': 1000, 'row 2': 1602, 'row 3': 2275, 'row 4': 2931, 'row 5*': 3581, 'row 6*': 4231, 'row 7*': 4881}
sub = 'PHerc0358, volume 20250821151737 (9.362 um per voxel, 113 keV), crumpled core, native XYZ ~ (2600, 4100, 9900).  Reader V3 (public model, frozen: no training, no tuning).'
common = ['Green outline: the single area of 3.94 cm2 of the submission image (mesh X5b), unchanged. Rows are numbered as on the sheet; rows 1 to 4 are measured, the labels with * are the positions where further rows would lie at the mean pitch of 6.1 mm.',
          'Nothing in the panels is drawn, restored or completed by hand: grey values are the model output; the outline, the row labels (in the margin) and the 1 cm bar are computed; the outline is interrupted where it would come near a mark of the prediction.']
surf = 'Surface: the mesh X5b (fable0358_x5b), bit for bit, plus the same face followed outwards in the CT alone (no ink input) by a pile follower: least-squares horizon that follows the slopes of the CT layering (structure tensor averaged over the pile), locked on a measured air->papyrus face wherever exactly one lies within 2.5 voxels, carried by the layering under contact; second pass anchored on the faces whose ordered return test lands on X5b (controls: the faces one lamella above and below land one lamella above and below).'
legC = 'Panel C: light grey = mesh X5b (darker: X5b under a touching lamella). Dark green = measured face, supported (anchor of a passed return test, or nearer than 1.9 mm to X5b or to an anchor). Pale green = carried by the layering under contact inside the supported part (the reader is not valid there). Blue = measured face, NOT supported. Beige = carried by the layering elsewhere: not a measurement, lamella unknown.'
cm = (os.path.exists(f'{T0}/keep/Gx_cons_rv3tta.npz') and 'cons_rv3tta') or 'rv3_o+00_reverse'
specs = {
 'PHerc0358_siteB_F1_geom_GLOBAL': dict(geo=f'{T0}/keep/Gc_geo.npz', map=f'{T0}/keep/Gc_{cm}.npz', scale=3, title='PHerc0358, site B — sheet F1 unrolled around the area of the submission (mesh X5b + parts supported by this study) — EXAMINATION IMAGE',
    panel_titles={'A': 'A.  Ink prediction: Reader V3, mean of 4 passes; linear tone 0.20 (white) to 0.70 (black). Grey-blue: no surface', 'B': 'B.  CT 1-2 voxels under the surface (fibres); prediction of panel A in red', 'C': 'C.  Origin of every pixel (legend below)'},
    footer=[surf, legC + ' On withheld parts of X5b the measured faces nearer than 1.9 mm fall back on X5b within 2 voxels for 89-92 % of their points, and the faces of cells that pass the return test for 66 % (14 cells of 21): supported does not mean proven.'] + common),
 'PHerc0358_siteB_F1_geom_GLOBAL_faces_a_l_air': dict(geo=f'{T0}/keep/Gc_geo.npz', map=f'{T0}/keep/Gc_{cm}.npz', scale=3, air_only=True, only_status=[1, 2, 5], panel_c=False, title='PHerc0358, site B — sheet F1 unrolled, measured faces in the air only (mesh X5b + supported parts) — EXAMINATION IMAGE',
    panel_titles={'A': 'A.  Ink prediction: Reader V3, mean of 4 passes; linear tone 0.20-0.70. Beige: face under a touching lamella (not shown: reader not valid). Grey-blue: no surface', 'B': 'B.  CT 1-2 voxels under the surface; prediction of panel A in red'}, footer=[surf] + common),
 'PHerc0358_siteB_F1_geom_TOUT_y_compris_non_soutenu': dict(geo=f'{T0}/keep/Gx_geo.npz', map=f'{T0}/keep/Gx_{cm}.npz', scale=3, title='PHerc0358, site B — everything followed from X5b by the pile follower, INCLUDING parts that are NOT supported and parts carried under contact (lamella not proven there)',
    panel_titles={'A': 'A.  Ink prediction: Reader V3, mean of 4 passes; linear tone 0.20-0.70', 'B': 'B.  CT 1-2 voxels under the surface; prediction of panel A in red', 'C': 'C.  Origin of every pixel (legend below)'},
    footer=[surf, legC, 'A mark seen on a blue or beige part of this image is not known to be on the sheet F1.'] + common),
 'PHerc0358_siteB_F1_geom_TOUT_temoin_ordre_inverse': dict(geo=f'{T0}/keep/Gx_geo.npz', map=f'{T0}/keep/Gx_rv3_o+00_forward.npz', scale=3, panel_b=False, panel_c=False, title='CONTROL of the image of everything followed: Reader V3 with the plane order inverted',
    panel_titles={'A': 'A.  Reader V3, inverted plane order (procedure control); linear tone 0.20-0.70'}, footer=common[1:]),
 'PHerc0358_siteB_F1_geom_TOUT_temoin_plans_melanges': dict(geo=f'{T0}/keep/Gx_geo.npz', map=f'{T0}/keep/Gx_rv3_o+00_reverse_shuffle.npz', scale=3, panel_b=False, panel_c=False, title='CONTROL of the image of everything followed: Reader V3 with the planes permuted',
    panel_titles={'A': 'A.  Reader V3, permuted planes (procedure control); linear tone 0.20-0.70'}, footer=common[1:]),
}
os.makedirs(f'{T0}/tmp', exist_ok=True); os.makedirs(f'{T0}/examen', exist_ok=True)
for k, sp in specs.items():
    sp.update(out=f'{T0}/examen/{k}.png', jpg=f'{T0}/examen/{k}.jpg', subtitle=sub, rows=rows, zone=zone, lo=0.2, hi=0.7); json.dump(sp, open(f'{T0}/tmp/spec_{k}.json', 'w'), indent=1)
print('\n'.join(specs))
