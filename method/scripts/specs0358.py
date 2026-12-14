"""Write the image specs of the PHerc0358 submission (final image, controls, complementary renders)."""
import json, os, sys
R = sys.argv[1]; P = '/workdir/pommeret/ink0306/prix_out/'
G = P + 'fable0358_gauche/'; F3 = P + 'fable0358_3/'
os.makedirs(R + '/specs', exist_ok=True)
ink = ("Ink: Reader V3 (public weights, frozen, never trained on PHerc0358), 17 CT planes centred on the air/papyrus interface, "
       "mean of 4 passes (depth 0, -2, +2 voxels; input rotated by 90 degrees). Linear tone 0.20 (white) to 0.70 (black). Blue-grey: outside the surface.")
note = "Rows are marked in the margins. No stroke has been drawn, restored or completed. The 1 cm bar is measured in 3D along the mesh."
rows = [["row 1", 905], ["row 2", 1480], ["row 3", 2150], ["row 4", 2800]]
letters = [{"id": "a", "box": [1364, 1614, 1223, 1659], "hside": "left"}, {"id": "b", "box": [1356, 1696, 2295, 2606], "hside": "right"},
           {"id": "c", "box": [2015, 2278, 2217, 2306], "hside": "left"}, {"id": "d", "box": [1950, 2278, 2414, 2673], "hside": "right"},
           {"id": "e", "box": [2018, 2310, 1166, 1285], "hside": "left"}]
W2 = dict(sgeom=G + 'keep/Wv2_geom.npz', window=[798, 2934, 572, 2708], lo=0.2, hi=0.7, rows=rows)
surf = ("Surface: air-exposed face of the papyrus sheet at site B, followed by height continuity from a seed through the left fold "
        "(CT only, no ink information), flattened with flatboi (SLIM) and rotated so that the rows are horizontal; mesh PHerc0358_fable_gauche_W2.tifxyz. "
        "Window: 2136 x 2136 px = 20.0 x 20.0 mm nominal (4.0 cm2).")
head = "PHerc0358 (volume 20250821151737, 9.362 um) - mesh PHerc0358_fable_gauche_W2"
specs = {
 'final': dict(W2, map=G + 'maps/Wv2_cons_rv3tta.npz', letters=letters, title=head + " - ink prediction",
               out=R + '/soumission/final/PHerc0358_fable_gauche_W2.png', footer=[ink, surf, note]),
 'ctrl_forward': dict(W2, map=G + 'maps/Wv2_rv3_o+00_forward.npz', title="CONTROL - " + head + " - depth order of the input reversed",
               out=R + '/soumission/final/controls/PHerc0358_fable_gauche_W2_control_reversed_depth.png',
               footer=["Same mesh, window and tone as the submitted image; single Reader V3 pass with the CT planes fed in the opposite depth order (the side facing the papyrus instead of the air).", surf]),
 'ctrl_shuffle': dict(W2, map=G + 'maps/Wv2_rv3_o+00_reverse_shuffle.npz', title="CONTROL - " + head + " - CT planes randomly permuted",
               out=R + '/soumission/final/controls/PHerc0358_fable_gauche_W2_control_shuffled_planes.png',
               footer=["Same mesh, window and tone as the submitted image; single Reader V3 pass with the 17 CT planes randomly permuted in depth.", surf]),
 'ctrl_single': dict(W2, map=G + 'maps/Wv2_rv3_o+00_reverse.npz', title=head + " - single Reader V3 pass (depth 0)",
               out=R + '/soumission/final/controls/PHerc0358_fable_gauche_W2_single_pass.png',
               footer=["Same mesh, window and tone as the submitted image; one Reader V3 pass at depth 0, without averaging.", surf]),
}
for name, mesh, mp, ex in [('F1b', 'PHerc0358_fable3_F1b', 'F1b_cons_rv3tta.npz', 'PHerc0358_F1b_EXAMEN_non_qualifiant.json'),
                           ('W4F', 'PHerc0358_fable3_W4F_rangee2_complete', 'W4F_cons_rv3tta.npz', 'PHerc0358_rangee2_entiere_W4F_EXAMEN_non_qualifiant.json')]:
    e = json.load(open(F3 + 'evidence/' + ex))
    lt = [{"id": l['id'], "box": l['box'], "hside": "left"} for l in e.get('letters', [])]
    specs['comp_' + name] = dict(map=F3 + 'maps/' + mp, sgeom=F3 + 'keep/%s_geom.npz' % name, window=e['window'], lo=0.2, hi=0.7, letters=lt,
        title="PHerc0358 (volume 20250821151737, 9.362 um) - mesh %s - ink prediction" % mesh,
        out=R + '/soumission/complementary/%s.png' % mesh,
        footer=[ink, "Complementary surface of the same sheet (see ADDITIONAL_INFO.md). " + note])
for k, s in specs.items():
    json.dump(s, open(R + '/specs/%s.json' % k, 'w'), indent=1)
print(' '.join(specs))
