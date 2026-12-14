# Method

| File or folder | Contents |
|---|---|
| [`ADDITIONAL_INFO.md`](ADDITIONAL_INFO.md) | The text sent with submission 03 (version 2): result, reading, mesh, image, false-positive controls, blind readings, fingerprints |
| [`METHOD.md`](METHOD.md) | How the meshes were made: requirements, order of the steps, every choice made by hand, and the script that follows it |
| [`scripts/`](scripts/) | The scripts of every study, one folder per study, **kept exactly as they were run** (they contain absolute paths of the machine they ran on) |
| [`environment/`](environment/) | Frozen Python environment of the studies, system description, SHA-256 of the Reader V3 weights |
| [`video/`](video/README.md) | Sources of the 4½-minute method video; the MP4 itself is an asset of the release `review-assets-v1` |

The regeneration of the submitted image from public inputs is in [`reproduce/`](../reproduce/README.md).

**Former layout.** The repository was organised differently until 2026-12-01, and the scripts, logs, specifications and the
video, which are kept unchanged, still use the old paths: `soumission/final/` is now `submissions/03_2026-11-11_X5/`;
`soumission/archive_v1_W2/final/` is `submissions/01_2026-11-10_W2/` (and `soumission/archive_v1_W2/complementary/`, `specs/`
are in its `extra/`); `soumission/repro/` is this folder, with `reproduce_image/` now `reproduce/`; `soumission/validation/`
and `soumission/team_edition/` are in `validation/`; `soumission/video/` is `video/` here.
