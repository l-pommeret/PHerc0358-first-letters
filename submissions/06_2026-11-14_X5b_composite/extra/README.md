# Submission 06 — 2026-11-14 (evening) — mesh `PHerc0358_siteB_X5b_geom_tout_y_compris_non_soutenu`, composite of Rectina m2 + Rectina m4 + `inkfond_held0841_A`

> Detailed description, written on 2026-12-01. The submitted files (images, JSON, meshes, `controls/`, `SHA256SUMS`) are in the parent folder, see [`../README.md`](../README.md); every other file named below is in this `extra/` folder.

**This image prints the team's reading under the signs.** The same map without any letter is in `without_letters/` (in this `extra/` folder); its control is in `../controls/`.

## Files

| File | Content |
|---|---|
| `lecture_1411_soir.jpg` | the submitted image as generated on 2026-11-14 at 21:50 (3520 × 3300 px; JPEG, no PNG was made): composite ink map of rows 1–4 of the sheet, with the team's reading of that evening ("ΔΑΙ / ΛΟΓΟΝΟΥ / ΙΗΔΙ … ΚΑΙΑ / Γ … ΙΨ") written in boxes placed under the signs, uncertain letters in red |
| `without_letters/composite_F1_gris.jpg` | the same composite map, same window, without any letter (14:54) |
| `../controls/composite_F1_TEMOIN_ordre_inverse.jpg` | control: the same three models with the CT planes in reversed depth order, same normalisation |
| `PHerc0358_siteB_X5b_geom_tout_y_compris_non_soutenu.tifxyz/` | the mesh ("geom" surface: X5b extended, including parts where no air/papyrus interface was measured — "tout y compris non soutenu" = everything, including the unsupported parts) |
| `regen/scripts/` | the scripts of the run, copied from the RAM disk where they ran: `d1_run.sh` (CT stack along the mesh normals, ±11 planes), `d2_infer.py` (inkfond_held0841_A), `d2_infer_rectina.py` (Rectina), `d2_infer_rv3.py`, `d5_composite.py` (the composite map and the letter-free images), `render_par.py`, `ct.py`, and other scripts of the same run |
| `regen/r1_run_rectina.sh`, `regen/rectina_sha256.txt` | download of the four public Rectina checkpoints with their SHA-256 check, and their inference |
| `regen/LISEZ_MOI_*.json`, `regen/rectina_specificite.json` | metadata of the run (chart 6573 × 8201 px, 17 planes, mirror test-time flips) |
| `provenance.json` | for each file: where it came from in the team's working tree, its date, its SHA-256 |

## How the image was made

1. Chart of the geom mesh at 1 px = 1 voxel, normals from the mesh; CT stack rendered along the normals (`d1_run.sh`).
2. Three frozen models run on the whole chart, in the reading order and in reversed depth order (control): Rectina m2,
   Rectina m4, `inkfond_held0841_A`.
3. `d5_composite.py`: each map normalised by its own reading (median → 0, 99.5th percentile → 1); composite = mean of
   the three; window x 2400–5800, y 1700–4700 of the chart (rows 1–4 of the sheet).
4. The reading was then written under the signs, in boxes placed by hand, by a script that was not kept.

Steps 1–3 are the scripts of `regen/`, kept as they were run (they contain absolute paths of the machine they ran on;
they have not been rerun for this repository); the script of step 4 is missing.

## Ink models

| Model | Public | Weights | SHA-256 |
|---|---|---|---|
| Rectina m2 | yes, https://huggingface.co/evilaliv3/rectina (CC BY-NC 4.0) | `m2/ckpt_020000.pth` | `dc39d5fa8fefe86455f92a415e03fb27d022b95299eea60fe175334774670386` |
| Rectina m4 | yes, same repository | `m4/ckpt_020000.pth` | `15e3814db216149d27dcbf0316999d9773c0a51d0dc24a3b561b07a4ad6f4e72` |
| `inkfond_held0841_A` | not when submitted; now a release asset of this repository, see [`../models/inkfond_held0841_A/`](../../models/inkfond_held0841_A/README.md) | `inkfond_held0841_A.safetensors` | `0d595490692be9b3d0f3a512e5d96f3784e8ce43e5b0ed91ba1020315f07dc6f` |

According to their published configurations and to the team's check, none of the three was trained on PHerc0358.
