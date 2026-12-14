# PHerc0358 — First Letters Prize: additional information

> Version 2, **submitted on 2026-11-11** (mesh `PHerc0358_siteB_X5`). It supersedes version 1 (mesh `PHerc0358_fable_gauche_W2`, submitted on 2026-11-10), which is kept unchanged in [`archive_v1_W2/`](../submissions/01_2026-11-10_W2/). The text below is the submitted text; the notes added later are dated. *Note of 2026-12-01: this is submission 03 of the seven that the team sent for PHerc0358; all are listed in [`submissions/README.md`](../submissions/README.md). The repository has since been reorganised; the link targets below point to the new places (`final/` → `submissions/03_2026-11-11_X5/`, `archive_v1_W2/` → `submissions/01_2026-11-10_W2/`, `repro/` → `method/` and `reproduce/`, `validation/` → `validation/` at the root); the text is unchanged.*

Scroll **PHerc0358**, volume **`20250821151737`** (9.362 µm, 113 keV, `20250821151737-9.362um-1.2m-113keV-masked.zarr`). Coordinates are native XYZ voxels of that volume, level 0.

## 1. Result

In the crumpled core of the scroll, around XYZ (2600, 4100, 9900) ("site B"), the papyrus is a stack of thin lamellae separated by air. We followed **one face of one lamella** in the CT alone, without any ink information, on both limbs of the fold that bends it on its left side (the lower limb, and the flank that rises from the fold), joined the two limbs, and flattened the result into the mesh **`PHerc0358_siteB_X5`** (7.80 cm² in 3D) with one extra condition: the horizontal papyrus fibres, measured in the CT away from the ink, must stay horizontal on both limbs.

On this face the frozen public ink model Reader V3 shows **rows of large letters** (signs 1.3 to 3.2 mm high, most of them 2.2–3.2 mm; rows 5.7–6.5 mm apart). The submitted area is a **single convex area of 3.947 cm² measured in 3D on the mesh** (octagon; 99.47 % of it lies on the mesh) containing three rows, the rows 2, 3 and 4 of the sheet, with **twelve letter-size signs**, numbered 1 to 12 on the image.

Submitted image: [`final/PHerc0358_siteB_X5.png`](../submissions/03_2026-11-11_X5/PHerc0358_siteB_X5.png).

What changed since version 1: the mesh now covers the whole area. Two places that version 1 left without surface, or filled by interpolation, are now the followed sheet itself: a 13.5 mm² blister of the lamella under the bar of row 2, where the earlier mesh passed 20–40 voxels too deep, and the bottom of the fold at row 4. The flank, with the first signs of rows 3 and 4 (signs 6 and 10), is part of the mesh. The area left without surface fell from 22.8 mm² to 2.1 mm².

## 2. Reading

**Reading by the team's Hellenists** (working edition of 2026-11-11, rows aligned on their right end, which is the end of the line; Leiden conventions: a dot below a letter marks a doubtful letter, `.` an illegible trace, `[ ]` letters restored from traces or lost):

| Row | Reading | Signs of the image |
|---|---|---|
| 1 (above the area) | … Σ Ω (traces only, very uncertain) | — |
| 2 | [Ε Ρ] **Γ̣ Ο̣ Ν Ο̣ Υ** — ἔ]ργον οὐ[…] or …γόνου | 13 (mark), 1, 2, 3, 4, 5 |
| 3 | [Τ Τ Α] **Β̣** [Κ] **Ν̣ Α** | 6, between 6 and 7, 7, 8, 9 |
| 4 | **Γ** . **Ν̣** [c. 2–3] **Ν** | 10, 11, 12 |

Inside the area the team reads **eleven letters: five certain** (Ν and Υ of row 2, Α of row 3, Γ and Ν of row 4) **and six doubtful** (Γ, Ο, Ο of row 2; Β and Ν of row 3; Ν of row 4), plus several traces. No word and no author is established; ἔργον οὐ is a hypothesis.

**Blind readings.** Renders of this face were read by isolated AI readers that were given only anonymous images mixed with positive and negative controls, without knowing which images were candidates or what we read (protocol in § 6). The table gives, for each sign of the image, what the two readers of the latest round read on the examination window of the previous mesh X3, whose ink map is identical to that of X5 on these signs (correlation 0.995; X5 itself has not yet been read blind). Certainty is the reader's own 0–1 judgement; bold = 0.5 or more.

| Sign | Row | Description | Reader A | Reader B |
|---|---|---|---|---|
| 1 | 2 | horizontal bar | Ο 0.27 | — |
| 2 | 2 | arch | **Π 0.55** | Ο 0.40 |
| 3 | 2 | Ν | **Ν 0.74** | **Ν 0.85** |
| 4 | 2 | curved stroke | Ι 0.42 | **Ι 0.55** |
| 5 | 2 | Υ | **Υ 0.65** | **Υ 0.75** |
| 6 | 3 | sign on the flank | **Γ 0.56** | Π 0.40 |
| 7 | 3 | upright with a dot below | Ι 0.39 | **Ι 0.50** |
| 8 | 3 | two uprights before Α | **Ι 0.72** (right upright) | **Ι 0.70**; Ν 0.30 (left upright) |
| 9 | 3 | Α | **Α 0.84** | **Α 0.88** |
| 10 | 4 | Γ on the flank | **Γ 0.79** | **Γ 0.85** |
| 11 | 4 | upright | **Ι 0.56** | **Ι 0.50** |
| 12 | 4 | Ν | **Υ 0.58** | Ν 0.40 |

Reader A reads **9** signs with certainty ≥ 0.5, reader B **8**; together **11 different signs** reach 0.5 in at least one reading. **Six signs are read with the same letter by both readers** (Ν and Υ of row 2, Ι and Α of row 3, Γ and Ι of row 4). On the same window of X4 (the same face extended over the whole flank), reader A reads 9 and reader B 6. All negative controls of these rounds received zero letters.

The bar of row 2 (sign 1) is the Γ of the team reading. On X5 the face is exposed to the air over two thirds of the 1.5 mm that follow its right end, and it carries no response there: the bar does not continue to the right, which supports Γ against Τ or Π.

Between sign 6 and sign 7, where the team reads a probable Α, the sheet followed through the blister carries one weak mark ("K2", around XYZ (2292, 4606, 9567), 1.2 × 0.65 mm at threshold 0.42, maximum 0.51 for Reader V3, 0.69 for a 3D U-Net). It is not read as a letter by the blind readers (round on the plate, 39 views) and is not counted above.

## 3. Mesh

[`final/PHerc0358_siteB_X5.tifxyz`](../submissions/03_2026-11-11_X5/PHerc0358_siteB_X5.tifxyz): tifxyz, one node every 4 voxels (971 × 1354 nodes), native XYZ level-0 coordinates, already flattened.

- Surface in 3D: 7.80 cm². In the area: 99.47 % on the mesh; 63 % on a measured air → papyrus interface (the rest is under contact with a neighbouring lamella, where the position is interpolated between measured parts).
- Distortion: 0.23 % of the mesh edges beyond ±20 %, 1.84 % beyond ±10 %. In the area, 0.12 % of the 75 µm cells beyond ±20 % and 2.41 % beyond ±10 %; outside the two grafted parts, 0.01 % and 0.20 %. No cell beyond ±20 % lies under a sign (nearest at 0.79 mm).
- Fibres: re-measured on the final mesh, the horizontal fibres stay within −0.4° (median) of the rows on both limbs near the fold; in the blister they rise by 1.5°.
- Official tool: `vc_render_tifxyz` (VC3D 66cb7c4) applied to this mesh and the public volume reproduces our CT stack over the two grafted parts (correlation 0.96–0.99 on five planes).

The mesh is built from the CT alone (no ink prediction enters the geometry). The steps are given in § 7 and in [`repro/METHOD.md`](METHOD.md).

## 4. Image

[`final/PHerc0358_siteB_X5.png`](../submissions/03_2026-11-11_X5/PHerc0358_siteB_X5.png), 6496 × 2724 px, with its numbers in [`final/PHerc0358_siteB_X5.json`](../submissions/03_2026-11-11_X5/PHerc0358_siteB_X5.json):

- panel A: ink prediction of Reader V3, frozen, 17 CT planes centred on the interface, mean of four passes (depth 0, −2, +2 voxels, and the input rotated by 90°), linear tone 0.20 (white) → 0.70 (black), one image pixel per voxel on the mesh, window 29.0 × 18.5 mm;
- panel B: the same window of the CT 1–2 voxels under the surface, papyrus fibres visible, with the prediction of panel A overlaid in red;
- 1 cm bar: 1070 px, length measured in 3D along the mesh;
- the outlined area (green), one rectangle around each row, and brackets with the size of the twelve signs (height × width, millimetres measured in 3D): 1: 1.28 × 3.00; 2: 1.66 × 1.58; 3: 2.23 × 4.13; 4: 1.81 × 1.29; 5: 3.21 × 2.95; 6: 2.85 × 2.87; 7: 2.70 × 1.13; 8: 3.01 × 3.15; 9: 3.12 × 2.45; 10: 2.71 × 3.15; 11: 2.15 × 0.81; 12: 2.75 × 3.33;
- nothing is drawn, restored or completed: grey values are the model output, and every annotation line is interrupted wherever it would come within 6 pixels of a mark of the prediction.

## 5. False positives and hallucination

1. **The ink model is public, frozen and has never seen PHerc0358.** Reader V3 (https://huggingface.co/domenicor046/reader-v3, MIT licence) was used as published; no model was trained or fine-tuned for this image.
2. **Depth-order and permutation controls** (same mesh, window and tone, [`final/controls/`](../submissions/03_2026-11-11_X5/controls/)). Fraction of pixels above 0.5:

   | Map | Area (393 mm²) | Rows (312 mm²) | Interlines (59 mm²) |
   |---|---|---|---|
   | Reader V3, mean of 4 passes (submitted image) | **9.9 %** | 12.5 % | **0.00 %** |
   | Reader V3, single pass | 10.2 % | 12.8 % | 0.00 % |
   | Reader V3, reversed depth order | 0.10 % | 0.08 % | 0.12 % |
   | Reader V3, reversed order, mean of 4 passes | 0.04 % | 0.05 % | 0.00 % |
   | Reader V3, permuted planes | 0.08 % | 0.03 % | 0.16 % |

   The controls are not empty: a few spots of 0.03–0.22 mm² (maximum 0.56) appear in them, none of letter size (the signs cover 1.3–4.3 mm²). In the reversed order, 5.9 % of the pixels of the arch (sign 2) exceed 0.5, in a spot of 0.13 mm² at its left foot.
3. **Four ink models agree**: Reader V3, a tube-shaped 3D model, a 3D U-Net and TRACE place the same marks at the same places (6.0–9.9 % of the area above 0.5; reversed order 0.00–0.46 %).
4. **Several independent surfaces agree.** The ink map of X5 equals, at the same 3D points, those of the earlier meshes of the same face: X3 (correlation 0.995), X1 (0.988), W6 (0.977), WL (0.960); each was built and flattened independently.
5. **The strokes are physically in the CT.** At the interface, the raw CT is darker under the strokes of the secure signs (−2.2 to −4.0 standard deviations against random placements on the same face), and a small CT-texture classifier trained on some rows recovers the marks of a held-out row (version 1, § 5.4, unchanged).
6. **No virtual uncovering.** The image uses only the CT as scanned. We tested replacing the material that covers the face by synthetic air: it creates strokes under contacts, and its permuted-plane control lights up (4.4 % instead of 0.08 %); it is not used anywhere in this submission.
7. **Known reservations.** The flank and the lower limb are joined at row 4 by the layer orientation of the CT (the layer lines from the foot of the flank reach the lower limb within 3 voxels in median), not by an interface followed across the fold; at row 4 the two limbs are therefore the same layer to within one lamella. The bottom of the fold at row 4 (10.5 mm²) is mostly under contact and is rendered stretched by 19 % along the rows. Sign 6 has no CT darkening at the interface. The bar of row 2 runs along the fibres. The left edge of the area keeps 1.5 mm² without surface, under contact.

## 6. Blind readings

Protocol: the renders of each study, mixed with positive controls (the prize-winning line of PHerc0306B, the known text of PHerc0841, the …ΝΗΜ… row of PHerc0358) and negative controls (reversed depth order, permuted planes, the CT without any model, opposite walls of air pockets, bare faces, a dense mass that passes the automatic controls), were renamed at random and given to two isolated AI readers in turn (GPT-6.1 Sol at maximum effort, then GPT-6 Astra at extra-high effort), without any report. The readers listed every letter with its position and a 0–1 certainty. Summaries in French: [`validation/blind_reading/`](../validation/blind_reading/).

Rounds on this face since version 1: the fold flank (X1: readers A and B each read 8 signs ≥ 0.5, 9 together); the fibre-conditioned mesh X3 (A 9, B 8, 11 together, table of § 2); the extended flank X4 (A 9, B 6; nothing on the far flank); the plate under the bar (the mark K2 is not read as a letter). In all rounds, **every negative control received zero letters** and the positive controls were recognised. The final mesh X5 has not yet been read blind; its neutral set is ready.

## 7. Reproduction

[`repro/METHOD.md`](METHOD.md) gives the system requirements, the environment and the order of the studies; each study's scripts are in their own folder of `repro/scripts/`. Inputs: the public CT volume (downloaded by block), seed points, the public Reader V3 weights.

*Added on 2026-12-01:* the submitted image and its four controls can be regenerated from the public CT volume, the public Reader V3 weights and the submitted mesh with one script or one Docker image, [`reproduce/`](../reproduce/README.md); the regenerated files are byte-identical to the submitted ones. [`repro/METHOD.md`](METHOD.md) now also lists, step by step, the choices made by hand during the construction of the mesh.

## 8. Fingerprints

`final/SHA256SUMS` lists the SHA-256 of the submitted image, its JSON, the controls and every file of the mesh. Reader V3 weights: `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a`.
