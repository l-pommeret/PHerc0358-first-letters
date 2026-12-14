# PHerc0358 — First Letters Prize: additional information

Scroll **PHerc0358**, volume **`20250821151737`** (9.362 µm, 113 keV, `20250821151737-9.362um-1.2m-113keV-masked.zarr`). Coordinates are given as native XYZ voxels of that volume, level 0.

## 1. Result

In the crumpled core of the scroll, around XYZ (2722, 3362, 10323) ("site B"), the papyrus is a stack of five to six thin lamellae separated by air. We followed **one air-exposed face of one lamella** in the CT, without using any ink information, unrolled the fold that bends it on its left side, and flattened it into the mesh `PHerc0358_fable_gauche_W2`. On this face the frozen public ink model Reader V3 shows **four rows of large letters**, 2.3 to 3.3 mm high, with an interline of about 6 mm, all with the same orientation, inside a **20.0 × 20.0 mm window (4.0 cm²)**. We read ten letters: **Ω / ΓΟΝΟΥ / Ι … ΝΑ / Ν**.

Submitted image: [`final/PHerc0358_fable_gauche_W2.png`](../PHerc0358_fable_gauche_W2.png).

## 2. Reading

**Reading by the team's Hellenists (10 letters):**

| Row | Reading |
|---|---|
| 1 | **Ω** |
| 2 | **ΓΟΝΟΥ** (γόνου, genitive of γόνος?) |
| 3 | **Ι … ΝΑ** |
| 4 | **Ν** |

Below: what independent blind readers read on renders of this face, and where the letters are.

The image was read by **isolated blind readers** (AI readers that were given only anonymous images mixed with positive and negative controls, without knowing which image was the candidate; see § 6). Four readings of renders of this face are available (two rounds × two readers). Certainty is the reader's own 0–1 judgement.

| Row | Sign (left to right) | Blind readings (certainty) | Approximate XYZ |
|---|---|---|---|
| 1 | sign at the right end | Ν 0.43 / 0.67 / 0.58; Ω 0.42 | (3659, 3442, 9542) |
| 2 | horizontal bar (2.8 × 1.1 mm) | Τ 0.31–0.34 (or Γ, Π) | (2558, 4306, 9115) |
| 2 | arch | Ο 0.40–0.44 / Π 0.45 | (2436, 4189, 9051) |
| 2 | **Ν** (letter *a* on the image) | 0.70 / 0.84 / 0.74 / 0.79 / 0.82 | (2531, 3792, 9210) |
| 2 | curved stroke | Ϲ 0.57 (on the row-2 render W4F), 0.34–0.45 elsewhere | (2859, 3497, 9588) |
| 2 | **Υ** (letter *b*) | 0.79 / 0.80 / 0.85 / 0.86 / 0.75 | (3099, 3346, 9903) |
| 3 | **Ι** with a dot below (letter *e*) | 0.51 / 0.48 / 0.66 / 0.60 / 0.55 | (2242, 4123, 9742) |
| 3 | vertical stroke just before Α (letter *c*) | 0.67 / 0.68 / 0.82 / 0.73 / 0.68 | (2514, 3356, 10173) |
| 3 | **Α** (letter *d*) | 0.86 / 0.85 / 0.86 / 0.86 / 0.86 | (2715, 3368, 10382) |
| 4 | Ι | 0.34 / 0.38 / 0.57 / 0.43 | (2162, 4059, 10328) |
| 4 | **Ν** (group at the right) | 0.50 / 0.54 / 0.60 / 0.59 / 0.74 | (2120–2295, 3355–3437, 10683–10740) |

Summary of the blind readings: **six letters are read with certainty ≥ 0.5 by both readers of a round** (Ν and Υ of row 2, the two Ι and the Α of row 3, the Ν of row 4); **three more reach 0.5 in at least one reading** (the sign of row 1, the curved stroke of row 2 as lunate sigma, the Ι of row 4); the bar and the arch of row 2 remain uncertain. Fragments between the Ι and the Α of row 3 and at the left of row 4 were not identified by the blind readers.

Layout: the rows stop at the same vertical on the right, followed by 10–17 mm² of the same face exposed to the air with no response at all; on the left of row 2, the face beyond the fold carries no ink response either (9–30 mm²). A short line surrounded by blank papyrus, with large spaced letters, near the core of the scroll, is compatible with an end-title; this is a hypothesis only.

## 3. Mesh

[`final/PHerc0358_fable_gauche_W2.tifxyz`](../PHerc0358_fable_gauche_W2.tifxyz): tifxyz, scale 0.125 (one vertex every 8 chart pixels), native XYZ level-0 coordinates, flattened with flatboi (SLIM energy, VC3D) and rotated so that the rows are horizontal.

- Valid surface 5.32 cm², of which 3.31 cm² is the measured air/papyrus interface (the rest is interpolated under contacts).
- Distortion: median stretch 1.001 along the rows and 1.004 along the columns; 5–95 % quantiles within 0.96–1.05; **0.29 %** of the measured faces stretched beyond ±20 %.
- The submitted window covers 3.52 cm² of valid surface measured in 3D.

The mesh is built from the CT alone: interfaces air → papyrus are detected in a thick slab around a guide surface, a height-continuous face is grown from a seed on the letter Ν ("peeling"), meshed and flattened. No ink prediction enters the geometry. Only the final rotation angle of the chart (8.25°, to make the rows horizontal) was measured on a previous ink map.

## 4. Image

[`final/PHerc0358_fable_gauche_W2.png`](../PHerc0358_fable_gauche_W2.png), produced by [`repro/scripts/make_submission_image.py`](../../../method/scripts/make_submission_image.py) from the spec `specs/final.json`:

- ink: Reader V3, frozen, 17 CT planes centred on the interface, mean of four passes (depth 0, −2, +2 voxels, and the input rotated by 90°), linear tone 0.20 (white) → 0.70 (black);
- 1 cm bar: 1058 px, length measured in 3D along the mesh (9.99999 mm);
- letter dimensions (pixels, millimetres measured in 3D): **a** (Ν) 250 × 436 px = 2.34 × 4.10 mm; **b** (Υ) 340 × 311 px = 3.20 × 2.95 mm; **c** (vertical stroke just before Α) 263 × 89 px = 2.45 × 0.87 mm; **d** (Α) 328 × 259 px = 3.11 × 2.44 mm; **e** (Ι) 292 × 119 px = 2.73 × 1.12 mm (height × width);
- rows 1–4 marked by ticks in the margins, outside the image.

## 5. False positives and hallucination

1. **The ink model is public, frozen and has never seen PHerc0358.** Reader V3 (https://huggingface.co/domenicor046/reader-v3, MIT) is a 2D-stem 3D U-Net with a 17-plane input; it was trained by its author on other scrolls (PHerc0343P, PHerc0009B). We did not train or fine-tune any model for the submitted image.
2. **Depth-order and permutation controls** (same mesh, window and tone, [`final/controls/`](../controls/)): with the CT planes fed in the reversed depth order, or randomly permuted, the letters disappear. On the face F1 of the same sheet, the fraction of pixels above 0.5 drops from 7.3 % to 0.32 % (reversed) and 0.08 % (permuted); on W2, to 0.21 % and 0.11 %.
3. **Empty parts of the same face.** On the same face, exposed to the air and with CT texture as strong as under the letters, 17 mm² on the right of the rows give 0.00 % of pixels above 0.5, and the face beyond the left fold gives no letter. The model does not turn any relief of this face into strokes.
4. **The strokes are physically in the CT.** At the interface plane, the raw CT shows a thin crackled crust confined to the strokes of Α, Ι, Ν and of the bar ([`validation/figures/`](../../../validation/figures/)). A small texture classifier that sees only 0.25 mm of CT (narrower than a stroke), trained on three rows with the Reader V3 map as label, recovers the marks of the fourth, held-out row (AUC 0.86; 0.93 with a 0.57 mm field; 0.45 with shifted labels) and, trained on this face only, finds the known letters of the row …ΝΗΜ… 2.4 cm away (AUC 0.95).
5. **Several independent geometries and models agree.** Three independent constructions of the face (studies 2, 3 and the left-fold study: different charts, peels and flattenings) give the same marks (correlation 0.96–0.997 between their maps), and four ink models (Reader V3, TRACE, a tube-shaped 3D model, a 3D U-Net) place the same marks at the same places.
6. **Known reservations.** The bar of row 2 runs along the fibres, 1.3 mm from the fold hinge, and a fibre relief cannot be excluded there. The curved stroke between Ν and Υ follows the edge of a small lamella fragment stuck on the face. Several weak marks of rows 3 and 4 have little crackle support.

## 6. Blind readings

Protocol: the renders of each study, mixed with positive controls (the prize-winning line of PHerc0306B, the known text of PHerc0841, the …ΝΗΜ… row of PHerc0358) and negative controls (reversed depth order, permuted planes, opposite walls, bare faces, a dense mass that passes the automatic controls), were renamed at random and given to two isolated AI readers in turn (GPT-6.1 Sol at maximum effort, then GPT-6 Astra at extra-high effort), without the study's report. The readers listed every letter with its position and a 0–1 certainty. Four rounds have been completed ([`validation/blind_reading/`](../../../validation/blind_reading/)). In round 4, on the renders of the submitted mesh W2 itself, reader A read 4 letters with certainty ≥ 0.5 (Ν, Υ, Α, Ι) and reader B 5 (Α, Ν, Υ, Ι, and the Ν of row 4); without knowing our reading, reader A read row 2 as « Γ Ο Ν Ι Υ » (Γ 0.41, Ο 0.45, Ν 0.79, Ι 0.42, Υ 0.74). In round 3 (renders F1b and W4F of the same face), reader A read 7 letters with certainty ≥ 0.5 and reader B 5; the lunate sigma of row 2 was read by reader A only (0.57), reader B reading a vertical stroke there (Ι 0.35).

Results: all negative controls received **zero letters** from all readers; the positive controls were recognised (0306B: 4–5 letters, 0841: 3–6 letters). On this face: see the table of § 2.

## 7. Reproduction

[`repro/METHOD.md`](../../../method/METHOD.md) gives the system requirements, the environment and the commands. Inputs are the public CT volume (downloaded by block), a seed point, and the public Reader V3 weights.

## 8. Fingerprints

`final/SHA256SUMS` lists the SHA-256 of the submitted image, its JSON and every file of the mesh. Reader V3 weights: `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a`.
