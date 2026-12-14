# Method

Sections 1 to 5 describe the mesh X5 and the image of submission 03. Section 6 describes what was changed after it, for the meshes
of submissions 04 to 07.

The surface and the image were produced by automated Python scripts run on one workstation; no stroke was traced by hand and no ink map enters the geometry. Human inputs: the choice of the region (site B), seed points of the peeling, the decision to follow the sheet through the fold at the left of rows 2–4, the bounds of the cross-section models at the fold, and the image windows. Manual traces made by the team on the raw CT were used only to choose the region and in diagnostic figures; they never enter the geometry, the ink prediction or the image.

## 1. System requirements

- Linux x86-64, Python 3.12+ (tested with 3.14.7), one NVIDIA GPU with ≥ 12 GB (tested on an RTX A6000, CUDA 13.0, torch 2.13), 32 GB of RAM, about 30 GB of free disk for the CT blocks and the intermediate slabs.
- Python packages: `environment/requirements-frozen.txt`.
- VC3D (Volume Cartographer 3D) AppImage: commit `ccb4318` for `flatboi` (SLIM flattening, version-1 steps) and commit `66cb7c4` for the check with `vc_render_tifxyz`.
- Reader V3 weights: https://huggingface.co/domenicor046/reader-v3 (`reader-v3.pth`, sha256 in `environment/model_sha256.txt`).
- The public CT volume `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr` (level 0), read block by block (`ct.py` in each study folder downloads missing blocks into a local cache).

The scripts in `scripts/` are kept exactly as they were run: they still contain the absolute paths of the machine they ran on; set them to your own folders before running.

The last step, the regeneration of the submitted image from the submitted mesh and the public inputs, does not need them: [`reproduce/`](../reproduce/README.md) is self-contained (one script or one Docker image) and gives byte-identical files. The choices made by hand while building the mesh are listed, step by step, in § 4.

## 2. Pipeline

The surface was built by successive studies; each one starts from the outputs of the previous one, and each study's scripts are in its own folder of `scripts/`.

### 2.1 Face F1 and mesh W2 through the left fold (`scripts/study2_peel/`, `scripts/left_fold_W2/`)

Unchanged from version 1:
1. thick slab of the native CT around a coarse mesh of the region; every air → papyrus interface in the slab (threshold 100 after lateral smoothing σ = 1.5, at least two air voxels below 92 just before), sub-voxel position (`render_thick.py`, `crossings.py`);
2. height-continuous growth of one face from a seed (`peel.py`), mesh and SLIM flattening (`make_source_mesh.py`, `flatboi`), render and snapping onto the interface (`render_thick.py`, `snap_flat.py`);
3. guide chart across the left fold from parallel cross-sections (`guide_f1curves.py`, `guide_sections.py`, `guide_assemble2.py`), slab around it (`render_par.py`), interfaces, peeling, meshing, flattening and rendering (`chain_all.sh`): mesh W2.

### 2.2 W5: holes under thin contacts (`scripts/contact_W5/`)

The face W2 re-rendered in a thicker slab; the air gap above the face is measured at each pixel; holes where the covering lamella touches the face are filled by the face position interpolated from the measured neighbourhood, then snapped again where an interface exists (chart W5, same frame as W2).

### 2.3 The flank and its union with W5: X1 (`scripts/flank_WL/`, `scripts/flank_X1/`)

The face of the upper limb of the fold (the flank, with signs 6 and 10) is followed from the air in cross-sections of a local fold frame (`FV_frame.npz`), extended upwards and downwards, and joined to W5 section by section at the foot of the fold; the union is flattened (SLIM) and the non-flattenable border seams are removed by a purely metric criterion.

### 2.4 Fibre-conditioned flattening: X3 (`scripts/fibres_X3/`)

The direction of the horizontal papyrus fibres is measured in the CT under the face, away from the ink pixels (projection estimator on 3 mm blocks); the flattening of X1 is redone with an as-rigid-as-possible term on the 3D triangles plus a term requiring the fibres to be horizontal lines of the chart. W5 more than 6 mm right of the fold keeps its coordinates. Export: `x_export_mesh.py --repair` (one node every 4 voxels), render of a 25-plane stack from the mesh alone, Reader V3 and controls (`x3_chain.sh`).

### 2.5 The blister under the bar of row 2: P1/P2 (`scripts/plate_P1/`)

In the 13.5 mm² that X3 removed under the bar of row 2, the face at the air is followed through the fold in cross-sections (`p3_faces.py`, `p4_peel.py`, `p5_curves.py`): lower limb up to the foot of the flank, then the flank face measured at the air. Flattened on its own (`p6_surface.py`, `p11_reflat.py`), it shows that X3 passed 20–40 voxels too deep there, under a blister of the lamella.

### 2.6 Final mesh X5 (`scripts/final_X5/`)

1. `s1_patch.py`: model of the sheet at the fold, section by section, from smooth 2D fields (upper limb = measured flank face; lower limb = W5 cells of the floor; cubic arc where they do not touch), resampled every voxel of arc length;
2. `s2_graft.py`: graft into the chart of X3 (the blister, small holes, and X3 pixels more than 3 voxels from the measured flank face); model nodes that coincide in 3D with kept X3 pixels are pinned, the others placed by a discrete harmonic map (cotangent weights);
3. `f2x_fibflat.py` (the solver of 2.4, options `--zeroang` and `--nofib` in the graft), two passes; `f3_rechart.py`;
4. `s4_snap.py`: snapping of the graft onto the interface (median displacement −0.07 voxel);
5. bottom of the fold at row 4: `r1_stream.py`, `s1b_patch4.py`, `r2_streamctl.py`, `s2b_graft4.py`, `s7_row4.sh` (layer lines of the CT structure tensor from the foot of the flank to the start of the lower limb, with the same lines started 6–24 voxels deeper as control);
6. `x5_final.sh`: export with `--protect` (out-of-tolerance cells of the two grafts are kept and counted), stack, Reader V3 at five depths and rotated input in both depth orders, permuted planes, the other ink models; `c1_vccheck.py`: check with `vc_render_tifxyz`;
7. `x_zone.py` (convex area of 3.947 cm² measured in 3D around the twelve signs), `x_mkspecs.py`, `make_exam_image.py` (the submitted image and its controls).

## 3. Run time

On our workstation: about 15 minutes per 5 cm² chart for slab, peeling and flattening; 2–5 minutes per Reader V3 pass; one to two hours per study at the fold.

## 4. Choices made by hand, step by step

Every step below is an automated script; what a person chose is listed under **Chosen**, with the value that was used. The
commands are those of the runs that produced the submission (working folders of the runs: `keep/` geometry and stacks, `maps/`
ink maps, `surfaces/` meshes, `private/` sign definitions). Chart coordinates are pixels of the flattened chart (1 px = 1 voxel),
given as row,column; `(a, b, c)` are the coordinates of the local fold frame defined in step 4.

Two geometry steps read an ink map, in ways that cannot move a stroke: in step 2 the chart is rotated rigidly in its own plane so
that the rows are horizontal (the angle was measured on the ink map of step 1); in step 6 (whose fibre field steps 8 and 9 reuse)
the pixels where the ink map exceeds 0.42 (dilated by 6 px) are *excluded* from the measurement of the fibre direction, so that
strokes cannot steer it.
Everything else in the geometry comes from the CT.

**1. Region and first face F1** (`scripts/study2_peel/`).
- Chosen: the region, site B, around XYZ (2600, 4100, 9900), where an earlier exploration render of the crumpled core showed
  marks of letter size aligned in rows; the team's manual traces on the raw CT were used to look at it and never enter any
  computation. Starting surface: `B_long_flat.tifxyz`, a rough flattened mesh of the region from that exploration (not included
  here); it only defines the slab in which the interfaces are searched.
- Chosen: the seed of the peeling, chart pixel `2760,2860` on plane 48 of the slab (on the face that carries the pair of marks
  later read Ι Α in row 3); the mesh window `180,3900,150,3600` (rows, columns) and the node step (12 voxels).
- Run: `render_thick.py B_long_flat.tifxyz BL_thick.npy --half 48` (slab of ±48 voxels) → `crossings.py` (all air → papyrus
  interfaces) → `peel.py --seed 2760,2860,48` (height-continuous growth of one face) → `surfstack.py … 1 L1` →
  `fibangle.py` (fibre angle 42.41°, automatic) → `rotate_stack.py … 42.41371536254883 R1` →
  `make_source_mesh.py R1_geom.npz L1win_source.tifxyz 180,3900,150,3600 12` →
  `flatboi L1win_source.tifxyz --output=L1win_flat.tifxyz --keep=20 50 --tol=0.0001` (VC3D `ccb4318`, SLIM) →
  `render_thick.py L1win_flat.tifxyz F_thick.npy --half 20` → `snap_flat.py` (snapping onto the interface) →
  `infer_stack.py F1_stack.npy maps F1 --centre 12 --models rv3 --faces reverse,forward`. Output: face F1 (4.2 cm²) and its maps.

**2. Mesh W2 through the left fold** (`scripts/left_fold_W2/`; the mesh of version 1).
- Chosen: to follow the sheet through the fold on the left of rows 2–4; the local frame of the cross-sections, centred near the Ν
  of row 2 (`xsec.py`, writes `keep/frame0.npz`); the range and spacing of the cross-sections (offsets −976 to 1760 every
  16 voxels, 172 sections); the offsets of the cross-section models of the fold (`guide_sections.py` arguments `off0,off1,step` = `A,1400,96`, run for six starting offsets A); the seed of the
  peeling, chart pixel `1012,1812` on plane 56 (on the Ν of row 2); the in-plane rotation of the chart, 8.25°.
- Run: `getvol.py`, `mkvolU.py` (CT blocks) → `xsec.py` → `guide_f1curves.py keep/gsF1.npz -976,1760,16` →
  `guide_sections.py keep/gsU_partN.npz A,1400,96` (once per offset) → `guide_assemble2.py keep/chart2_v2.npz keep/gsF1.npz keep/gsU_part?.npz`
  (guide chart) → `render_par.py keep/chart2_v2.npz keep/c2v2_thick.npy --half 56` → `chain_all.sh v2 1012,1812,56 8.25`
  (interfaces, peeling, `make_source_mesh.py`, `flatboi`, rotated chart, slab of ±20, snapping, Reader V3) → `q_wv2.sh Wv2`
  (other readers and controls) → `consensus.py Wv2` → `export_q.py` (mesh `PHerc0358_fable_gauche_W2.tifxyz`, one node every 8 voxels).
- Image of version 1: window `798,2934,572,2708`, row positions and the boxes of the five measured letters set in
  `specs/final.json` (now in [`submissions/01_2026-11-10_W2/extra/specs/`](../submissions/01_2026-11-10_W2/extra/specs/)); `make_submission_image.py specs/final.json` and the three `specs/ctrl_*.json`.

**3. W5: holes and margins of W2** (`scripts/contact_W5/`).
- Chosen: the two chart windows in which W2 is extended by following the same lamella, rows `2600–3272` × columns `450–2900`
  (under row 4) then rows `650–3272` × columns `450–2950` (holes and margins), and the tracking settings below.
- Run: `render_par.py Wv2_geom.npz keep/W2_thick56.npy --half 56 --pkey Q` → `peel_stack.py keep/W2_thick56.npy Wv2_geom.npz keep/P0 --nopeel`
  → `extend.py keep/P0_geom.npz keep/E6 2600,3272,450,2900 --iters 20 --band 10 --sig 12 --half 16 --maxh 3 --fill 0.2 --slope`
  → `extend.py keep/E6_geom.npz keep/E7 650,3272,450,2950 --iters 14 --band 10 --sig 12 --half 16 --maxh 3 --fill 0.2 --slope`
  → `w5_chain.sh` (chart W5, slab ±24, snapping, Reader V3 and controls). Output: `keep/W5_geom.npz`, same frame as W2.

**4. The flank (upper limb of the fold) and its frame** (`scripts/flank_WL/`).
- Chosen: the fold frame, centred on chart point `2160,1230` of W2, at the sign later read Β in row 3 (`a` along row 3, `c` down the columns, `b` normal to the
  sheet, air side); the bounds of the resampled volume in that frame, a −1000…200, b −250…950, c −450…1050; an extra CT block
  (x 3072–3840, y 3840–5120, z 9984–10624, as passed to `getvol.py`); the seed of the flank face `200,450,166` (on the flank of
  row 2, the place identified in step 2) with tolerance 2.5; the bounds of the flank state, `-450,1250,-250,1750`; the growth
  settings (slab of ±36, 10 iterations); the mosaic window `0,3435,0,5091`.
- Run: `sec.py 2160,1230 view/secB` → `mkfv.py view/secB_frame.npz keep/FV.npy -1000,200,-250,950,-450,1050` →
  `getvol.py 3072,3840,3840,5120,9984,10624 keep/volE.npy` → `limbstack.py keep/FV.npy keep/LS.npy -150,-900` → `crossings.py` →
  `peel.py … --seed 200,450,166 --tol 2.5 --maxsurf 1` → `surfstack.py … 1 keep/LQ` → `relimb.py init … keep/RS0.npz -450,1250,-250,1750`
  (copied as `RA0.npz`) → ten times `relimb_iter2.sh keep/RA{i-1}.npz keep/RA{i}.npz a{i} 36 260 1.5 0` →
  `state2geom.py keep/RA10.npz view/secB_frame.npz keep/LA_Q_geom.npz 64` → `make_source_mesh.py`, `flatboi`,
  `tifxyz2chart.py … keep/LA_chart.npz --ref Wv2_geom.npz` → `mosaic.py Wv2_geom.npz keep/LA_chart.npz keep/M2_chart.npz` →
  `make_source_mesh.py keep/M2_Q_geom.npz surfaces/WL_source.tifxyz 0,3435,0,5091 12`, `flatboi`, `tifxyz2chart.py`,
  `render_par.py --half 24`, `snap_flat.py`, readers. Outputs: `keep/FV_frame.npz`, `keep/FV.npy`, flank state `keep/RA10.npz`.

**5. X1: the flank joined to W5** (`scripts/flank_X1/`).
- Chosen: the number of growth iterations of the flank on an enlarged grid (c −1450…1750, b −250…2050): the state after 2
  iterations, `RB2`, is used for X1 (12 iterations, `RB12`, are used for row 4 in step 9); the two thresholds of the metric
  clean-up of the export (plates stretched by more than 10 % removed if they touch the border or exceed 1 mm²; folds of more than
  12 voxels filled); the search boxes of the signs (`private/signdef_XF.json`).
- Run: `grow_loop.sh RB 1 12` (from `keep/RB0.npz` = `RA10` of step 4) → `chain_full.sh X1 keep/RB2.npz` (`patches.py`
  hinge band, `union.py`, `make_source_mesh.py`, `flatboi`, `tifxyz2chart.py`, `render_par.py --half 24`, `snap_flat.py`, readers)
  → `x_chain_final.sh X1 PHerc0358_siteB_X1 XF --repair --interior=180 --despike` → `x_finish.sh XF PHerc0358_siteB_X1 private/signdef_XF.json X1`.

**6. X3: fibre-conditioned flattening** (`scripts/fibres_X3/`).
- Chosen: the block size and step of the fibre measurement (320 and 80 px); the weights of the solver (`--lam 30 --iters 120
  --wblock 0.15 --sig 2`); the column beyond which W5 keeps its coordinates (2700, about 6 mm right of the fold); the search boxes
  of the signs (`private/signdef_XG.json`, those of X1 moved to the new chart). The sensitivity to these settings is given in the
  study report.
- Run: `g0_patches.py`; `g1_fix_source.py` → `f1b_fibproj.py X1_stack.npy X1_cons_rv3tta.npz keep/X1_fibP.npz 320 80 keep/X1_patches_excluded.npy`
  → `f2_fibflat.py keep/X1c_geom.npz X1_labels.npz keep/X1_fibP.npz keep/ff_F.npz --lam 30 --iters 120 --cut wide --exclude keep/X1_patches_excluded.npy --wblock 0.15 --sig 2 --region 0,99999,0,2700 --pinx 2700 --fixw5 1`
  → `f3_rechart.py keep/ff_F.npz keep/X1c_geom.npz X1_labels.npz keep/X3_geom.npz`; `g2_labels.py` →
  `x3_chain.sh X3 PHerc0358_siteB_X3 XG --repair --interior=180 --despike`.

**7. P1/P2: the blister under the bar of row 2** (`scripts/plate_P1/`).
- Chosen: the CT block around the blister (z 9024–9920, y 4032–5056, x 2048–2944, as passed to `loadblock.py`); the six seeds of
  the face growth (they give the same face on 90–99 % of it); the in-plane rotation of the re-flattened plate (3°); the image windows.
- Run: `loadblock.py 9024 9920 4032 5056 2048 2944 blk.npy` → `p3_faces.py`, `p4_peel.py` (air faces, growth from the seeds) →
  `p5_curves.py` → `p6_surface.py P1` → `render_par.py keep/P1_chart.npz P1_thick.npy --half 24 --proc 6` →
  `snap_flat.py P1_thick.npy keep/P1_chart.npz P1` → `chain_read.sh P1` → `p11_reflat.py P1 P2 --rot 3`. This study measures the
  face that step 8 grafts; its own mesh is not part of X5.

**8. X5, first graft: the blister and the foot of the flank** (`scripts/final_X5/`).
- Chosen: the extent along `c` of the hinge model (`CLO, CHI = -480, 450` in `s1_patch.py`) and the lengths sampled along the lower limb and up
  the flank (`SFL, SRI = 260, 720` voxels); the flank state `RB2`; the same solver settings as step 6, with the column `2860`.
- Run: `e1_cache.py` → `s1_patch.py RB2` → `s2_graft.py patch.npz X5s` →
  `f2x_fibflat.py keep/X5s_geom.npz keep/X5s_geom.npz XG_fibP.npz keep/ff5_A.npz --lam 30 --iters 120 --cut none --exclude keep/X5s_excluded.npy --wblock 0.15 --sig 2 --region 0,99999,0,2860 --pinx 2860 --fixw5 1 --zeroang --nofib keep/X5s_graft.npy`
  → `f3_rechart.py keep/ff5_A.npz keep/X5s_geom.npz keep/X5s_geom.npz keep/X5a_geom.npz --pad 0` →
  `s4_snap.py keep/X5a_geom.npz keep/X5s_geom.npz keep/X5_geom.npz` → second pass `s5_pass2.py`, `f2x_fibflat.py`, `f3_rechart.py`,
  `s6_carry.py` → `keep/X5b_geom.npz`.

**9. X5, second graft: the bottom of the fold at row 4.**
- Chosen: the extent along `c` of the row-4 model (`CLO, CHI = 380, 1010` in `s1b_patch4.py`; `SFL, SRI = 320, 420`);
  the flank state `RB12`; the nine sections of the preliminary test (`r1_stream.py`).
- Run: `r1_stream.py` (test) → `s1b_patch4.py RB12` → `r2_streamctl.py` (control: the same streamlines started 6–24 voxels deeper)
  → `s7_row4.sh` (`s2b_graft4.py`, relaxation of the graft alone, `f3_rechart.py`, `s4b_snap4.py`) → `keep/X6_geom.npz`.

**10. Final mesh, stack, maps and image.**
- Chosen: the search boxes and the numbering of the 14 marks (`reproduce/inputs/X5/PHerc0358_siteB_X5_signdef.json`: which
  marks are numbered, nothing about their shape); the shape of the area (8 sides, `KGON=8`) and its target, 3.96 cm²; the image
  layout and texts (`reproduce/inputs/X5/specs/`).
- Run: `x5_final.sh` → `x3_chain.sh X6 PHerc0358_siteB_X5 XJ --repair --interior=180 --despike --protect=keep/X6_protect.npy`
  (export of the mesh `PHerc0358_siteB_X5.tifxyz`, chart from the mesh alone, stack, Reader V3 passes and controls) →
  `x5_post1.sh`, `x5_post2.sh` (`KGON=8 x_zone.py XJ private/signdef_X5.json private/XJ_signs_zone.json X6`, `x_mkspecs.py`,
  `make_exam_image.py`). From the mesh onwards, `reproduce/reproduce.sh` reruns these computations from public inputs.

## 5. Regenerating the submitted image

See [`reproduce/README.md`](../reproduce/README.md): `reproduce.sh` (or the Docker image) takes the submitted mesh, the
public CT and the public Reader V3 weights, and regenerates `PHerc0358_siteB_X5.png` and its four controls byte for byte.

## 6. After X5: the meshes of submissions 04 to 07

As for X5, the surface is decided from the CT alone.

### 6.1 X5b and X5c (`scripts/x5b_x5c/`) — submissions 04 and 05

We checked X5 over its whole chart. The air → papyrus face is followed in the CT from twelve seeds, one per numbered sign, and
compared with the mesh (`a0_chart.py`, `b1_faces_nb.py`, `c1_trackall.py`, `c2_devmap.py`). It can be followed over 81 % of the
chart, and lies within 1.5 voxels of X5 on 85 % of that part. It is more than 3 voxels away in 71 small blocks.

A gap alone proves nothing, because the follower can step onto the neighbouring sheet where two sheets touch. Each block goes
through four tests on the CT (`c3_ordered.py`, `c5_dip.py`, `c8_combine.py`, `c11_twosided.py`): do the twelve seeds agree, does
the face return to the right sheet, does the dip of the CT layers lead to it, and is it reached from two opposite sides. The face
must also be found again with another threshold (`c10_settings.py`), and the corrected mesh must sit on a measured interface more
often than X5 did (`c9_closure.py`). `c12_decision.py` applies the rule. Five blocks pass:

- **X5b** = X5 + the block of sign 6 (7.2 mm², where X5 had stepped onto the sheet above) + the bay on its left (2.7 mm² that X5
  left without surface; `e0_bay.py`, `e1_baytrack.py`) + two small blocks outside the area (1.5 and 1.2 mm²).
- **X5c** = X5b + two narrow ridges at the start of row 2 (0.4 and 0.5 mm²).

The correction is applied along the normals (`d0_correction.py`), the surroundings are flattened again as rigidly as possible
(`d1_reflat.py`), and only the nodes of these parts are replaced (`m0_mesh.py`, `m0_mesh_c.py`). Runs: `run_all.sh "0 10 11"` for
X5b, `run_stage1_c.sh` for X5c.

- Chosen by hand: the thresholds of the tests and the window of the bay.
- The part of the rule that admits the two ridges was added late, after a trial ink reading had drawn our attention to that place.
  The test itself uses the CT only and was applied to all 71 blocks.
- Not checked: the parts of the area where the face cannot be followed, under contact with the next sheet (12.5 %).

### 6.2 The extended surface (`scripts/extension_1/`, `scripts/extension_2/`) — submissions 06 and 07

The mesh `PHerc0358_siteB_X5b_geom_tout_y_compris_non_soutenu` is X5b, node for node, plus what could be followed around it.

1. `extension_1/`: the same face is followed outwards in four windows (top, bottom, left, right), along the air or under short
   contacts, guided by the dip of the CT layers (`grow.py`, `certify.py`, `relax.py`).
2. `extension_2/`: the CT is resampled along that first surface, used only as a frame. The depth of the sheet is solved by least
   squares from the dip of the whole pile of layers, and locked onto a face only where a single one is possible (`pile.py`,
   `stageA.py`, then `stageB.py`). Return tests: `rt.py`. Test on parts of X5b held out: `holdout.py`. Assembly and export:
   `final1.sh`, `final2.sh`.

The name means "everything, including what is not supported". Around X5b, part of this surface is only carried by the layering of
the CT, and we have not proved that it stays on the same sheet. The new parts were not flattened again as a whole.
