# Submission 02 — 2026-11-11 (about 00:56) — mesh `PHerc0358_siteB_W6`

> This is the detailed description of this submission (written on 2026-12-01). The submitted files (images, JSON, meshes, `controls/`, `SHA256SUMS`) are in the parent folder, see [`../README.md`](../README.md); every other file named below is in this `extra/` folder.

The image and its folder were finished on 2026-11-11 between 00:49 and 00:52 and submitted through the form a few
minutes later. The image, its JSON, the mesh, the controls, the scripts and the validation files are the files of that
night, unchanged (fingerprints written then: `../SHA256SUMS`, named `SHA256SUMS_original_2026-11-11` until 2026-12-01); this description and
`provenance.json` (SHA-256 of every file) were written on 2026-12-01.

## Files

| File | Content |
|---|---|
| `PHerc0358_siteB_W6.png` | the submitted image (5908 × 3277 px) |
| `PHerc0358_siteB_W6.json` | the numbers printed on it: window (26.25 × 24.3 mm), 1 cm bar (1062 px, measured in 3D), area, rows, the eleven measured signs |
| `PHerc0358_siteB_W6.tifxyz/` | the mesh (tifxyz, one node every 4 voxels, native XYZ level-0 coordinates of volume `20250821151737`, flattened) |
| `../controls/` | same mesh, window, tone and annotations: reversed depth order, permuted planes, single pass |
| `regen/` | `METHOD_W6.md` (method and regeneration as written that night), the scripts of the study and the image specifications |
| `validation/` | figures and JSON: readers and controls in the same window and tone, distortion map of the area, fibre directions, comparison with the earlier surfaces W5 and W2, check with `vc_render_tifxyz` |
| `ADDITIONAL_INFO_W6_draft.md` | the accompanying text drafted that night; its header says it is a draft and it contains "[to complete]" markers; kept as written (only its link targets were updated on 2026-12-01 to this folder) |
| `provenance.json` | for each file: where it came from in the team's working tree, its date, its SHA-256 |

## How the image was made

Mesh W6 = the surface W5 (the mesh of submission 01 extended by a later study of the same face) re-flattened in one
piece (flatboi / SLIM) and exported as tifxyz. A CT stack of 25 planes is rendered from the tifxyz alone along the
mesh normals; Reader V3 (frozen) reads it in four passes (depth 0, −2, +2 voxels, input rotated by 90°), whose mean is
shown with a linear tone 0.20 → 0.70. Panel A: the prediction; panel B: the CT 1–2 voxels under the surface with the
prediction in red. Rectangles around rows 1–4, eleven signs measured in pixels and millimetres, and a convex hexagon
of **3.687 cm² measured in 3D** on the mesh (computed by script, not drawn by hand); 1 cm bar measured in 3D.
Regeneration: `regen/scripts/chain_w6.sh`, then `regen/scripts/finish.sh` (see `regen/METHOD_W6.md`). The scripts and
specifications are kept as they were run: they contain absolute paths of the machine they ran on.

## Ink model

Reader V3, public (MIT, https://huggingface.co/domenicor046/reader-v3), SHA-256
`ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a`, frozen; PHerc0358 is not in its declared training data.

## Format

Image named after its mesh, 1 cm bar measured in 3D, rows outlined, letter sizes in pixels and
millimetres, a single area of 3.687 cm² measured in 3D, public model, no character annotated. The area is a hexagon,
not a rectangle (the rules, as we read them, do not fix its shape).
