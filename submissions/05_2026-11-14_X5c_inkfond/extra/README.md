# Submission 05 — 2026-11-14 (morning) — mesh `PHerc0358_siteB_X5c`, ink model `inkfond_held0841_A`

> Detailed description, written on 2026-12-01. The submitted files (images, JSON, meshes, `controls/`, `SHA256SUMS`) are in the parent folder, see [`../README.md`](../README.md); every other file named below is in this `extra/` folder.

Two images of the same ink map were made at 08:45 and the submission was sent that morning. Both are here, unchanged.

## Files

| File | Content |
|---|---|
| `inkfond_held0841_A_encre_ton_commun.png` | 3400 × 2860 px: the ink prediction alone, grey levels, linear tone 0.20 → 0.70 (the tone used for every model in that comparison, hence "ton commun") |
| `inkfond_held0841_A_encre_sur_papyrus.png` | 3400 × 2860 px: the prediction laid over the CT 1–3 voxels under the face, in papyrus colours, with a tone adapted to this model |
| `../controls/inkfond_held0841_A_TEMOIN_ordre_inverse.png` | control: same model and window, CT planes in reversed depth order |
| `LISEZ_MOI_belle_image.json` | metadata of the series of images (window y 700–3360, x 1180–4460 of the X5c chart; 1 cm bar = 1069 px) |
| `PHerc0358_siteB_X5c.tifxyz/`, `PHerc0358_siteB_X5b.tifxyz/` | the meshes (ink map on X5c; CT background of the papyrus version from X5b), identical to those of submission 04 |
| `regen/inputs/inkfond_held0841_A_read.npz`, `…_reversed.npz` | the model's map on that window (computed on 2026-11-13 at 20:48; float16, NaN off the surface) and its reversed-order control |
| `regen/inputs/inkfond_held0841_A_inference_log.json` | the log of that inference (17 planes resampled at 8.64 µm, mirror test-time flips, 384-px tiles, stride 192) |
| `regen/make_ton_commun.py` | a short script written on 2026-12-01 that rebuilds the grey-level image from the map above |
| `provenance.json` | for each file: where it came from in the team's working tree, its date, its SHA-256 |

The captions printed on the images are in French ("feuille F1, rangées 1 à 4": sheet F1, rows 1 to 4; "aucun trait
dessiné": no stroke drawn).

## How the images were made

Same window and layout as submission 04, but the ink map comes from `inkfond_held0841_A` instead of Reader V3. The map
was computed on the X5c window on 2026-11-13 (see the log); the script that laid out the two images on 2026-11-14 was
not kept. Regeneration:
- grey-level image: `python regen/make_ton_commun.py regen/inputs/inkfond_held0841_A_read.npz out.png [font_dir]`.
  Checked against the submitted file: the image body is identical pixel for pixel; 489 pixels of the caption differ
  (font kerning), 99.995 % of the image is identical.
- papyrus version: not regenerated (its CT planes under X5b and its adapted tone were not kept).
- the map itself: [`../models/inkfond_held0841_A/`](../../models/inkfond_held0841_A/README.md) gives the weights (release
  asset of this repository) and a minimal inference script.

## Ink model

`inkfond_held0841_A` is Reader V3 fine-tuned by the team (1 500 updates) on two surfaces of PHerc1447 (w058, w060) only;
no PHerc0358 data was used in its training. Its weights
are a release asset of this repository: `inkfond_held0841_A.safetensors`, 272 770 952
bytes, SHA-256 `0d595490692be9b3d0f3a512e5d96f3784e8ce43e5b0ed91ba1020315f07dc6f`; details and download in
[`../models/inkfond_held0841_A/README.md`](../../models/inkfond_held0841_A/README.md).
