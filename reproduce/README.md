# Regenerating the submitted image from public inputs

This folder regenerates the submitted image of submission 03 (version 2),
[`submissions/03_2026-11-11_X5/PHerc0358_siteB_X5.png`](../submissions/03_2026-11-11_X5/PHerc0358_siteB_X5.png), and its four
control images ([`controls/`](../submissions/03_2026-11-11_X5/controls/)), from:

- the submitted mesh [`PHerc0358_siteB_X5.tifxyz`](../submissions/03_2026-11-11_X5/PHerc0358_siteB_X5.tifxyz);
- the public CT volume of PHerc0358, `20250821151737-9.362um-1.2m-113keV-masked.zarr`, level 0, downloaded chunk by chunk from
  `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr`
  (1,496 chunks of 128³ voxels, 2.9 GB);
- the public Reader V3 weights, `reader-v3.pth` from https://huggingface.co/domenicor046/reader-v3 (revision `aee1d64`),
  SHA-256 `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a`, checked before use;
- the public `vesuvius` package of the Vesuvius Challenge (https://github.com/ScrollPrize/villa, commit
  `ccb431818fa68059138f2c964ae299fc474ff116`, folder `vesuvius/src`), which defines the Reader V3 network and its pre- and
  post-processing;

and then compares the regenerated files with the submitted ones, pixel by pixel.

**Result (2026-12-01, run from an empty folder on an NVIDIA RTX A6000): the five regenerated PNG files are byte-identical to the
submitted ones, and so are the five JSON files of numbers printed on them.** The eleven ink maps (nine passes and two means) are
also bit-identical to the maps computed for the submission. The whole run takes about 6½ minutes (CT download about 1 minute). It
was run three times from an empty folder: once with the Python environment of the submission, twice with a new environment built
from `requirements.txt` alone.

## Run it

### With Docker

From the root of the repository:

```bash
docker build -f reproduce/Dockerfile -t pherc0358-reproduce .
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/work:/work" pherc0358-reproduce
cat work/X5/compare_report.md
```

The image is also built by [`.github/workflows/reproduce-image-docker.yml`](../.github/workflows/reproduce-image-docker.yml). We
tested the steps natively, not inside Docker, which is not installed on our workstation.

### Without Docker

```bash
uv venv --python 3.14.7 venv && uv pip install --python venv/bin/python -r reproduce/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
PYTHON=$PWD/venv/bin/python WORK_DIR=$PWD/repro_out reproduce/reproduce.sh X5
```

`reproduce.sh` fetches `vesuvius/src` at the pinned commit with `git` (sparse, about 20 MB) unless `VILLA_SRC` points to it.
Other settings (all optional) are listed at the top of the script: `WORK_DIR`, `CT_CACHE`, `READER_V3_WEIGHTS`, `RENDER_PROCS`,
`FONT_DIR`, `GPU_MEM_GIB`, `CUDA_VISIBLE_DEVICES`. Every step is skipped when its output exists, so an interrupted run can be resumed.

### System requirements

| | |
|---|---|
| OS | Linux x86-64 (Docker: NVIDIA Container Toolkit) |
| GPU | one NVIDIA GPU; 2.6 GB of GPU memory were used (the script caps the model at 9.5 GB, `GPU_MEM_GIB`); driver supporting CUDA 13.0 (R580 or later) |
| RAM | 8 GB (measured: 4.8 GB at most for all processes together, 3.4 GB for the largest one) |
| Disk | 4 GB in `WORK_DIR`: 2.9 GB of CT chunks, 0.5 GB stack, 0.17 GB chart, 0.14 GB weights, 0.04 GB maps, 0.02 GB images |
| Network | at run time: the public S3 bucket and Hugging Face (and GitHub for `vesuvius/src` when not using Docker) |
| Time | 6 min 18 s measured on an RTX A6000 with 6 CPU processes (chart 25 s, CT download 1 min, stack 15 s, 9 model passes 3 min, images 1 min 20 s) |
| Docker image | about 6 GB (Python packages 5.3 GB, mostly the CUDA libraries shipped with PyTorch) |

## What the script does

| Step | Script (`src/`) | Same computation as ([`method/scripts/final_X5/`](../method/scripts/final_X5/)) | Output (in `WORK_DIR/X5/`) |
|---|---|---|---|
| 0 | `fetch_weights.py` | — | `../weights/reader-v3.pth`, SHA-256 checked |
| 1 | `mesh2chart.py` | `s7_mesh2chart.py` | `XJ_meshchart.npz`: 3D position and normal of every pixel of the flattened mesh (one pixel per voxel, 3881 × 5413), from the mesh alone |
| 2 | `render_stack.py --fetch-only` | — | the CT chunks that step 3 reads, in `CT_CACHE` (list in `XJ_stack_ct_chunks.txt`) |
| 3 | `render_stack.py`, `ctcache.py` | `render_par.py`, `ct.py`, stack fix of `x3_chain.sh` | `XJ_stack.npy`: 25 CT planes along the mesh normal (plane 12 = mesh, index increasing into the papyrus), trilinear sampling |
| 4 | `infer_passes.py`, `readerv3.py` | `infer_stack.py`, `fastink_local.py` (`VillaFast`) | `maps/XJ_rv3_*.npz`: nine passes of the frozen Reader V3 on 17 planes (batch 4, overlap 0.5, four mirror flips, fp16) |
| 5 | `consensus.py` | `consensus.py`, `x5_post2.sh` | `maps/XJ_cons_rv3tta.npz` (mean of the four passes of the submitted image) and `maps/XJ_cons_rv3tta_FORWARD.npz` (control) |
| 5b | `check_signs.py` | rule of `x_zone.py` | recomputes the extent of every numbered sign from the regenerated map and checks it against `inputs/X5/…_signs_zone.json` |
| 6 | `make_exam_image.py` | `make_exam_image.py` | `images/PHerc0358_siteB_X5.png` and `images/controls/*.png`, each with its JSON |
| 7 | `compare.py` | — | `compare_report.md`: pixels, PNG bytes and JSON compared with `submissions/03_2026-11-11_X5/` |

The nine passes (`face:offset` in `infer_passes.py`): the four of the submitted image, `reverse:0`, `reverse:-2`, `reverse:+2` and
`reverse:0` with the input rotated by 90°; the controls `forward:0` (reversed depth order), `reverse:0` with the planes randomly
permuted (seed 358), and `forward:-2`, `forward:+2`, `forward:0` rotated (the reversed-order mean of four). "reverse" feeds the
planes from the deepest one to the surface, the order used for the submitted image.

`XJ` is the internal name of the final run of version 2; it is kept because the map file name is printed in the submitted JSON.

## Fixed inputs (`inputs/X5/`)

- `specs/*.json`: the text and layout parameters of each image (title, subtitle, panel titles, footer, tone 0.20–0.70, padding),
  exactly those of the submission. Paths are filled in by `reproduce.sh`.
- `PHerc0358_siteB_X5_signdef.json`: for each of the 14 marks (12 numbered signs, 2 unnumbered marks), its number, its row and a
  search box in chart pixels. These boxes were set by hand: they say where to look and how to number, nothing else.
- `PHerc0358_siteB_X5_signs_zone.json`: the output of `method/scripts/final_X5/x_zone.py` in the submission run: the extent of each sign
  (connected marks of the Reader V3 mean above 0.5 inside its search box) and the outlined area (the convex octagon of 3.947 cm²
  measured in 3D around the signs). `x_zone.py` also needs per-pixel geometry files of the mesh construction that are not part of
  the submission, so it is not rerun here; instead step 5b recomputes every sign extent from the regenerated map and checks that it
  is the same (14 of 14 identical).

`fonts/` holds the two DejaVu font files (version 2.37) used to draw the text of the submitted image, redistributed under their
licence (`fonts/LICENSE-DejaVu.txt`), so that the text pixels do not depend on the fonts installed on the host.

## If the comparison is not exact

On another GPU model, driver or library version, the model's floating-point results can differ in the last bits; a map value can
then change by 1/255 here and there, and so a few grey levels of the image. `compare_report.md` counts the differing pixels, gives
their largest difference and writes a mask of them next to each image (`*__diff_mask.png`). The text, the outline and the 1 cm bar do not depend on the map; the row rectangles, the brackets and the gaps cut in the
annotation lines move only where a map value crosses 0.5 or 0.45.

## Version 1 (mesh W2)

The image of version 1 (submission 01, [`PHerc0358_fable_gauche_W2.png`](../submissions/01_2026-11-10_W2/PHerc0358_fable_gauche_W2.png), superseded by version 2) cannot be regenerated
byte for byte from its submitted mesh. Its ink map was computed on the full-resolution geometry of the face (one 3D point per
voxel, snapped onto the measured interface), from which the submitted mesh was then exported with one node every 8 voxels; that
full-resolution geometry was a working file and has not been kept.

`reproduce.sh W2` runs the same steps on the W2 mesh alone (four passes of the image, reversed-order and permuted-plane controls,
the image script of version 1, `src/make_submission_image_v1.py`, with the specifications of `inputs/W2/specs/`). Measured on
2026-12-01: the regenerated image shows the same marks at the same places; inside the 20 × 20 mm panel the grey levels of the
regenerated and submitted images correlate at 0.990, and 13 % of the panel pixels differ by more than 8 grey levels (out of 255).
Against the ink map of the submission run (kept by the team, not in this repository), the regenerated map correlates at 0.993 in
the window and 99.1 % of its pixels are on the same side of 0.5. The 1 cm bar has the same length (1058 px); the 3D area of the
window is 3.48 cm² instead of 3.52 cm², because the mesh is coarser than the geometry used then. Run time: about 2½ minutes.
