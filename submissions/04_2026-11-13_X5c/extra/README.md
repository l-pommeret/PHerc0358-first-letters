# Submission 04 — 2026-11-13 (about 11:33) — mesh `PHerc0358_siteB_X5c`, Reader V3

> Detailed description, written on 2026-12-01. The submitted files (images, JSON, meshes, `controls/`, `SHA256SUMS`) are in the parent folder, see [`../README.md`](../README.md); every other file named below is in this `extra/` folder.

Two images of the same ink map were made at 11:14 and the submission was sent at about 11:33. Both are here, unchanged.

## Files

| File | Content |
|---|---|
| `PHerc0358_siteB_F1_rangees_1_a_4_encre_sur_papyrus.png` | 3400 × 2850 px: the ink prediction laid over the CT 1–3 voxels under the face, in papyrus colours ("ink on papyrus") |
| `PHerc0358_siteB_F1_rangees_1_a_4_encre_seule.png` | 3400 × 2850 px: the same prediction alone, in grey levels ("ink only") |
| `LISEZ_MOI.json` | the only metadata written with the images: chart window (y 700–3360, x 1180–4460 of the X5c chart), map used, CT planes used for the background, bar length (1069 px) |
| `PHerc0358_siteB_X5c.tifxyz/` | the mesh of the ink map |
| `PHerc0358_siteB_X5b.tifxyz/` | the mesh used for the CT background of the papyrus version (X5b and X5c differ only at two narrow ridges at the start of row 2) |
| `regen/inputs/PHerc0358_X5c_reader_maps_whole_chart_uint8.npz` | the ink maps of the whole X5c chart, uint8 = 255 × prediction: `cons_rv3tta` is the map of these images (Reader V3, mean of four passes), `cons_rv3tta_FORWARD` the same mean with the planes in reversed depth order (control), `rv3_*` the single Reader V3 passes and controls, `trace_*`, `tube_*`, `u3d_*` three other frozen readers, `valid` the surface; `LISEZ_MOI_maps_fable0358_x5b.txt` describes them (in French) |
| `regen/original_script/belle_image.py` | the script that made both images on 2026-11-13 |
| `regen/make_encre_seule.py` | a short script written on 2026-12-01 that rebuilds the grey-level image from the maps above |
| `provenance.json` | for each file: where it came from in the team's working tree, its date, its SHA-256 |

The captions printed on the images are in French ("feuille F1, rangées 1 à 4": sheet F1, rows 1 to 4; "aucun trait
dessiné": no stroke drawn).

## How the images were made

A window of 3280 × 2660 px (30.7 × 24.9 mm on the flattened chart; rows 1–4 of the sheet) is cut from the X5c Reader V3
map (frozen Reader V3, mean of four passes: depth 0, −2, +2 voxels and input rotated by 90°), with a linear tone
0.20 → 0.70 and a 1 cm bar of 1069 px on the flat chart (1 px = 1 voxel = 9.362 µm). For the papyrus version, the mean
of the CT planes +1…+3 voxels under the X5b surface is the background and the ink darkens it. No stroke is drawn and no
letter is written.

Regeneration:
- grey-level image: `python regen/make_encre_seule.py regen/inputs/PHerc0358_X5c_reader_maps_whole_chart_uint8.npz out.png [font_dir]`.
  Checked against the submitted file: the 3280 × 2660 px image body is identical pixel for pixel, the bar too; 327 of
  the 9.69 M pixels differ, all in the caption (font kerning).
- papyrus version: `belle_image.py` also reads a stack of CT planes under X5b that was kept on a RAM disk and no longer
  exists; it has to be re-rendered from `PHerc0358_siteB_X5b.tifxyz` and the public volume (for instance with
  `method/scripts/final_X5/render_par.py`) before the script can be rerun.
- the scripts are kept as they were run: they contain absolute paths of the machine they ran on.

## Ink model

Reader V3, public (MIT, https://huggingface.co/domenicor046/reader-v3), SHA-256
`ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a`, frozen; PHerc0358 is not in its declared training data.
