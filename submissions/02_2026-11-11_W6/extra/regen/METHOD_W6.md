# Reproduction of the image `PHerc0358_siteB_W6.png`

> DRAFT of 2026-11-11, not submitted. This file completes `repro/METHOD.md` of the earlier draft (surface W2); sections 1 and 2.1–2.2 of that file still describe how the face was first found and followed.

Scroll **PHerc0358**, volume **`20250821151737`** (9.362 µm per voxel, 113 keV, `20250821151737-9.362um-1.2m-113keV-masked.zarr`, level 0). All coordinates are native XYZ voxels of that volume.

The pipeline is a chain of Python scripts plus one VC3D tool (`flatboi`). No stroke is traced by hand; no ink map enters the geometry; no model is trained.

## 1. Two levels of reproduction

**Level A — from the submitted mesh to the submitted image (about 10 minutes, verified end to end).** The image is computed from the public CT volume and the tifxyz mesh of the package, and from nothing else:

```bash
PY=python; S=repro/scripts
# 1. chart at 1 pixel per voxel from the tifxyz alone (positions: cubic interpolation of the nodes; normals: -(dP/dx x dP/dy))
$PY $S/s7_mesh2chart.py final/PHerc0358_siteB_W6.tifxyz keep/W6_meshchart.npz
# 2. 25 CT planes along the normal, plane 12 on the mesh, index increasing into the papyrus (CT blocks are downloaded from the public bucket by ct.py)
$PY $S/render_par.py keep/W6_meshchart.npz keep/W6_stack.npy --half 12 --proc 8
# 3. Reader V3, frozen: 17 planes centred on the mesh, fed from the papyrus side to the air side ("reverse"); four passes
$S/gpu_infer.sh keep/W6_stack.npy maps W6 --centre 12 --models rv3 --faces reverse,forward --offsets 0
$S/gpu_infer.sh keep/W6_stack.npy maps W6 --centre 12 --models rv3 --faces reverse --offsets=-2,2
$S/gpu_infer.sh keep/W6_stack.npy maps W6 --centre 12 --models rv3 --faces reverse --rot90
$S/gpu_infer.sh keep/W6_stack.npy maps W6 --centre 12 --models rv3 --faces reverse --shuffle        # control: planes in random order (fixed seed 358)
$PY $S/consensus.py W6                                                                             # mean of the four passes -> maps/W6_cons_rv3tta.npz
# 4. signs, single area, image
$PY $S/w6_zone.py            # sign extents (marks of the map above 0.5); hexagonal area (3D area on the mesh), grown until 3.96 cm2 or until its outline is as close to another mark as to the enclosed signs (reached first: 3.69 cm2); metric audit
$PY $S/mkspecs.py            # specs of the image and of its controls
$PY $S/make_submission_image.py repro/specs/PHerc0358_siteB_W6.json
```

`chain_w6.sh` runs steps 1–3; `finish.sh` runs the specs, the images, the evidence figures and the checksums after `w6_zone.py`. The same script `make_submission_image.py` renders the controls (`repro/specs/*control*.json`): same mesh, same window, same tone, same annotations.

Independent check of step 2: the official tool `vc_render_tifxyz` (VC3D AppImage `66cb7c4`, 2026-11-06), given the public volume URL and the submitted mesh (`--scale 1 --num-slices 5 --crop-x 1900 --crop-y 1900 --crop-width 900 --crop-height 500`), returns five slices that match planes 10–14 of our stack, one to one and in the same depth order (correlation 0.954–0.982; mean absolute difference 3.4 grey levels; `validation/vc_render_tifxyz_check.json`).

**Level B — from the CT to the mesh.** The mesh is the result of four successive steps, each with its own scripts; only the last one is new here.

| step | study / scripts | what it does (CT only) |
|---|---|---|
| 1 | `study2_peel/` | all air → papyrus interfaces in a thick slab around a coarse mesh of the region; height-continuous growth of one face from a seed point (on the Ν of row 2) |
| 2 | `left_fold_W2/` | the same face followed through the fold on its left (guide chart from 172 parallel cross-sections), peeled again, flattened with flatboi/SLIM, rotated by 8.25° so that the rows are horizontal → surface W2 |
| 3 | `fill_W5/` (`extend.py`, `peel_stack.py --nopeel`, `w5_chain.sh`) | holes and margins of W2 filled by following the same lamella (local affine extrapolation, slope of the layering from the structure tensor, snapping on the top of the lamella, also under an air gap of 1–2 voxels) → surface W5 |
| 4 | this package | W5 re-flattened in one piece, re-rendered, re-snapped, cleaned and exported → mesh W6 |

Step 4 in detail:

```bash
$PY $S/s1_source_mesh.py surfaces/W6_source.tifxyz 8      # W5 positions (W2 domain + added pixels inside the text box enlarged by 1.5 mm), sigma-3 smoothing, 8-voxel grid
vcbin/flatboi surfaces/W6_source.tifxyz --output=surfaces/W6_flat.tifxyz --keep=50 60 --tol=0.00005     # SLIM, symmetric Dirichlet: energy 10.76 -> 8.012 in 7 iterations
$PY $S/s3_flat2chart.py surfaces/W6_flat.tifxyz keep/W6_chart.npz   # 1 px/voxel chart; RIGID placement (rotation 0.12 deg + translation) in the frame of W2/W5, fitted on 3D correspondences
$PY $S/render_par.py keep/W6_chart.npz keep/W6_thick24.npy --half 24 --proc 8
$PY $S/peel_stack.py keep/W6_thick24.npy keep/W6_chart.npz keep/W6s --nopeel     # interface re-measured pixel by pixel (found on 88.6 % of the chart), smoothed at sigma 4 px
$PY $S/s6_export_mesh.py keep/W6s_geom.npz final/PHerc0358_siteB_W6.tifxyz PHerc0358_siteB_W6 4 --repair
```

`--repair` is a purely metric cleaning: 75-µm cells stretched or compressed by more than 10 % that form a patch of at least 0.22 mm² next to the border of the mesh (seams where the lamella-following of step 3 reached a crumpled, compact part of the sheet) are removed from the mesh, with the rim behind them (22.2 mm² in all). The removed seams touch none of the thirteen marks of the submitted area: the nearest is 0.24 mm from the unnumbered mark at the left end of row 2 and 0.97 mm from a numbered sign. Two small marks of the top-left margin (0.25 and 0.12 mm², outside the area) lay inside a removed seam and are therefore no longer on the mesh. Interior relief is left as measured.

Level B has not been re-run from scratch in one go: steps 1–3 were run once, in their own studies, and step 4 starts from their saved geometry (`W5_geom.npz`, positions only). A clean end-to-end run from the public volume is still to be done (see ADDITIONAL_INFO_W6.md, § 9).

## 2. Human inputs

1. The choice of the region (site B) and the seed point of the peeling.
2. The decision to follow the sheet through the fold on the left of row 2.
3. The rotation of the chart (8.25°, step 2) was measured on an ink map of an earlier surface; it is a rigid rotation and changes no distance. In step 4 the frame of W2 is kept by a rigid fit on 3D positions.
4. The box that limits the added margins (step 4, `s1_source_mesh.py`): rows 600–3100, columns 450–2850 of the W5 chart.
5. The list `SIGNS` of `w6_zone.py`: which marks of the map are counted, each given by a search box. Extents, sizes, positions and the area are then computed from the map and the mesh.

None of these inputs uses a traced letter, and none enters the ink prediction.

## 3. System requirements

Linux x86-64, Python 3.12+ (tested 3.14.7), one NVIDIA GPU (2.1 GB used by Reader V3, 4.4 GB by the other readers), 16 GB of RAM, about 3 GB of disk for level A (CT blocks of the region: about 2.7 GB). Python packages: `environment/requirements-frozen.txt` of the earlier draft (numpy, scipy, torch, tifffile, Pillow, scikit-image, matplotlib). VC3D AppImage for `flatboi` (level B only) and, optionally, `vc_render_tifxyz` (check). Reader V3 weights: https://huggingface.co/domenicor046/reader-v3 (`reader-v3.pth`, sha256 `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a`).

The scripts still contain absolute paths of the machine they ran on; set them to your folders. A Docker image has not been built yet.

## 4. Run times (one workstation, shared)

flatboi 20 s; chart 1 min; slab ±24 voxels 1.5 min; snapping 3 min; export 1 min; stack from the mesh 1.5 min; Reader V3 15–35 s per pass on 5.7 cm²; zone and image 4 min.
