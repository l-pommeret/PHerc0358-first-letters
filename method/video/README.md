# Demonstration video (human-in-the-loop method)

**`PHerc0358_siteB_X5_method_video.mp4`** — 4 min 30 s, 1920 × 1080, 30 fps, H.264, 66.6 MB (sha256 in `SHA256SUMS`).
The MP4 file is not stored in git (67 MB): it is an asset of the release `review-assets-v1` of this repository. From a
clone: `gh release download review-assets-v1 --pattern PHerc0358_siteB_X5_method_video.mp4 --dir method/video`, then
`sha256sum -c SHA256SUMS` in this folder (or download it from the "Releases" page on GitHub).
It complements the written instructions [`../METHOD.md`](../METHOD.md): it shows, on the real CT and the real intermediates of the study, how the surface `PHerc0358_siteB_X5` and the submitted image were obtained, and marks every step where a person made a choice (orange **HUMAN INPUT** badge) as opposed to a scripted step (green **AUTOMATIC** badge).

| # | Chapter | What is on screen | Source of the pixels |
|---|---|---|---|
| 1 | The region | level-4 slices of the whole scroll with the footprint of X5; native slice z = 9900 around site B with the trace of X5 (and of the version-1 mesh W2) | public CT; meshes X5, W2 |
| 2 | Seeds and peeling | ±48-voxel slab around the coarse mesh `B_long_flat`; every air → papyrus interface; the seed of study 2 (pixel 2760, 2860 → XYZ 2715, 3364, 10329) and the growth of one face from it | slab and peeling **re-run for the video** with the same code as `method/scripts/study2_peel/crossings.py` and `peel.py` (thresholds 100 / 92, σ = 1.5, tolerance 2 voxels, stride 2) |
| 3 | Through the left fold and up the flank | 32 oblique CT sections across the fold, perpendicular to the rows (every 60 voxels), with the cut of the final mesh coloured by part: lower limb (W5), flank, blister graft (P1/P2), bottom of the fold at row 4; W2 on top | public CT, sampled on planes computed from X5; part labels from `PHerc0358_siteB_X5_masks_window_half_resolution.npz` |
| 4 | Flattening | X5 in 3D (shaded, textured with the CT under the face) morphing into its chart; CT under the face with horizontal guide lines; the fibre-direction figure of `validation/figures_X5/` | mesh X5; `XJ_CT_under_surface` map of the study |
| 5 | Stack | the 17 CT planes (−8 … +8 voxels) along the face, in the image window | public CT, resampled on X5 for the video |
| 6 | Reader V3 | the four passes (depth 0, −2, +2, rotated input) and their mean | maps computed by `method/scripts/final_X5/x5_final.sh` (read, not recomputed) |
| 7 | Image and controls | the submitted PNG; reversed depth order, reversed order mean of 4, permuted planes (same mesh, window, tone) | `submissions/03_2026-11-11_X5/PHerc0358_siteB_X5.png`; the study's maps |
| 8 | Human inputs | summary list | — |

Nothing in the video is drawn by hand, and **no letter is labelled**: the CT sections carry only the trace of the mesh; the only annotations on ink images are those of the submitted image itself (sign numbers, size brackets, area).

## Regenerating it

```bash
PY=/path/to/python            # numpy, scipy, pillow, tifffile, psutil; ffmpeg with libx264 on PATH
export VIDEO_WORK=/some/scratch   # CT block cache + intermediate arrays (about 2 GB; default ~/.cache/pherc0358_video)
export L4_NPY=/path/l4.npy        # optional: local copy of the level-4 volume (922 x 487 x 487); otherwise its chunks are downloaded
$PY prep_data.py              # CT sections, slab + peeling re-run, stack, map windows -> $VIDEO_WORK/cache (about 3 min)
$PY make_video.py             # frames -> ffmpeg -> PHerc0358_siteB_X5_method_video.mp4 (about 8 min on 8 cores)
$PY make_video.py --stills DIR --scale 0.25   # quick check: a few still frames per chapter
```

- `ctio.py` reads the CT (level 0, 128³ raw chunks) from local caches when present and otherwise downloads the missing chunks of the public volume `20250821151737-9.362um-1.2m-113keV-masked.zarr` into `$VIDEO_WORK/ct_cache`; the whole-scroll views use level 4.
- Inputs besides the CT: the submitted folder of submission 03 (mesh, image, JSON), `validation/figures_X5/PHerc0358_siteB_X5_fibre_directions_vs_rows.png`, and intermediates of the study that are not in this repository (the coarse mesh `B_long_flat`, the full-resolution W2 geometry, the X5 maps and masks), read from absolute paths set at the top of `prep_data.py`.
- Like the scripts of [`../scripts/`](../scripts/), these three scripts are kept as they made the released video: their paths are those of the machine they ran on, and they (and the captions of the video) refer to the former layout of this repository: `soumission/final/` is now `submissions/03_2026-11-11_X5/`, `soumission/repro/` is now `method/` (with `reproduce/`), `soumission/validation/` is now `validation/`, and `soumission/video/` is this folder.
