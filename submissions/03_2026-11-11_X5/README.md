# Submission 03 — 2026-11-11 (about 14:40) — mesh `PHerc0358_siteB_X5` ("version 2")

- **Files of the submission:** `PHerc0358_siteB_X5.png` (6496 × 2724 px, named after its mesh), its JSON (window, bar, sign boxes in px and mm,
  vertices of the area in chart pixels and native XYZ) and the mesh `PHerc0358_siteB_X5.tifxyz/` (one node every 4 voxels,
  native XYZ level-0 coordinates of volume `20250821151737`, 7.80 cm² in 3D, flattened; `meta.json` holds the distortion audit).
  `controls/`: same mesh, window, tone and annotations with the CT planes in reversed depth order (single pass, and mean of four
  passes), randomly permuted, and a single normal pass. `SHA256SUMS` lists all these files; they are unchanged since 2026-11-11.
- **How the image was made:** panel A, frozen Reader V3 on 17 CT planes centred on the surface, mean of four passes (depth 0,
  −2, +2 voxels, input rotated by 90°), tone 0.20 → 0.70, one pixel per voxel; panel B, the CT 1–2 voxels under the surface
  with the prediction in red. 1 cm bar measured in 3D, a rectangle around each row, twelve signs measured, one convex octagon of
  **3.947 cm² measured in 3D**. No stroke drawn, restored or completed; no character annotated.
- **Model:** Reader V3, public (MIT, https://huggingface.co/domenicor046/reader-v3), SHA-256 `ea405417…4d8a`, frozen, never
  trained on PHerc0358.
- **Regeneration:** byte-identical, from the public CT, the public weights and this mesh: [`reproduce/`](../../reproduce/README.md).
- **Documentation:** text sent with it, [`method/ADDITIONAL_INFO.md`](../../method/ADDITIONAL_INFO.md); how the mesh was made,
  [`method/METHOD.md`](../../method/METHOD.md) and the method video ([`method/video/`](../../method/video/README.md)).
