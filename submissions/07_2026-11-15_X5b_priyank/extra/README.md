# Submission 07 — 2026-11-15 — mesh `PHerc0358_siteB_X5b_geom_tout_y_compris_non_soutenu`, ink model of Priyank Aranke

> Detailed description, written on 2026-12-01. The submitted files (images, JSON, meshes, `controls/`, `SHA256SUMS`) are in the parent folder, see [`../README.md`](../README.md); every other file named below is in this `extra/` folder.

**Both images of this run print the team's reading** (typed under the image in one, boxed under each sign in the
other).

## Files

| File | Content |
|---|---|
| `F1_style_priyank.jpg` | 3520 × 3790 px (JPEG, made on 2026-11-15 at 11:27; no PNG was made): ink probability in a colour ramp at 50 % over the mean CT of planes −2…+2, a green rectangle over rows 2–3, a 1 cm bar, and the team's reading typed under the image |
| `F1_style_priyank_lettres.jpg` | 3520 × 3290 px (JPEG, same time): the same map with the read letters in boxes under each sign, without the rectangle |
| `../controls/F1_style_priyank_temoin_inverse.jpg` | control: same model and rendering, CT planes in reversed depth order |
| `PHerc0358_siteB_X5b_geom_tout_y_compris_non_soutenu.tifxyz/` | the mesh (the same "geom" surface as submission 06) |
| `regen/run_priyank.sh` | extracts 16 CT planes (offsets −7…+8 voxels) of the geom-chart stack in the window x 2400–5800, y 1700–4700, and runs the author's released inference code (reading order, and reversed order as control) |
| `regen/style_priyank.py` | renders the figures; the reading (letters, box positions, dots for uncertain letters) is written into this script by hand |
| `regen/run.log` | log of the run |
| `provenance.json` | for each file: where it came from in the team's working tree, its date, its SHA-256 |

## How the images were made

Same chart and CT stack as submission 06 (geom surface, rows 1–4 of the sheet). The model is run frozen on 16 planes
at 9.362 µm. The green rectangle is fixed in the script at 2990 × 1500 px = 28.0 × 14.0 mm = 3.93 cm² on the flat chart,
not measured in 3D. The scripts are kept as they were run (they contain absolute paths of the machine they ran on); they
need the CT stack of the geom chart (rendered by `extra/regen/scripts/d1_run.sh` of submission 06) and the released weights.
They have not been rerun for this repository.

## Ink model

Priyank Aranke's released model `studio-softloss-20261023`, public GitHub release
https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/tag/studio-softloss-20261023, file
`studio-softloss-20261023-ema.safetensors`, 893 443 724 bytes, SHA-256
`96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90`, used frozen. Its published training manifests,
checked by the team on 2026-11-15, list thirteen parent objects and no PHerc0358.
