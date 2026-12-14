# Ink model `inkfond_held0841_A` (submission 05, and one of the three models of submission 06)

`inkfond_held0841_A` is the public Reader V3 model fine-tuned by the team for 1 500 updates on two surfaces of
PHerc1447 (w058 and w060, scan at 8.64 µm) with their ink labels; all of PHerc0841 was held out, and **no PHerc0358
data was used**.

[Reproduce the fine-tune](#reproduce-the-fine-tune) · [Verification on PHerc0841](train/VERIFICATION.md)

## Weights

| | |
|---|---|
| File | `inkfond_held0841_A.safetensors` (safetensors, 508 tensors, no embedded metadata) |
| Size | 272 770 952 bytes |
| SHA-256 | `0d595490692be9b3d0f3a512e5d96f3784e8ce43e5b0ed91ba1020315f07dc6f` (also in `inkfond_held0841_A.safetensors.sha256`) |
| Where | asset of the release `review-assets-v1` of this repository (too large for git) |
| Base model | Reader V3, https://huggingface.co/domenicor046/reader-v3 (MIT), `reader-v3.pth`, SHA-256 `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a` |

Download into this folder and check, from a clone of this repository (GitHub CLI):

```bash
gh release download review-assets-v1 --pattern inkfond_held0841_A.safetensors --dir submissions/models/inkfond_held0841_A
(cd submissions/models/inkfond_held0841_A && sha256sum -c inkfond_held0841_A.safetensors.sha256)
```

(or download it from the "Releases" page of the repository on GitHub).

`training_record.json` gives what the training run recorded: base model and its SHA-256, the two training surfaces
and the SHA-256 of their data, number of updates, seed, loss, duration, SHA-256 of the output.

## Reproduce the fine-tune

From the repository root, use the Python environment described in [reproduce/README.md](../../../reproduce/README.md).
The pinned environment is Python 3.14.7 on Linux with the packages in `reproduce/requirements.txt`.
Training requires one CUDA GPU. Set `VILLA_SRC` to `vesuvius/src` from ScrollPrize/villa commit
`ccb431818fa68059138f2c964ae299fc474ff116`. The inputs, public source revision, file hashes and preparation
rules are in [train/DATA.md](train/DATA.md). The published PHerc1447 release supplies both ink labels and
certainty masks.

```bash
MODEL="$PWD/submissions/models/inkfond_held0841_A"
T="$MODEL/train"
WORK="$PWD/inkfond-work"
export VILLA_SRC=/path/to/villa/vesuvius/src
export CUDA_VISIBLE_DEVICES=0     # select the GPU to use
mkdir -p "$WORK"
python reproduce/src/fetch_weights.py "$WORK/reader-v3.pth"
python "$T/prepare.py" --download --source "$WORK/public-1447" --out "$WORK/data"
python "$T/train.py" --data "$WORK/data" --base "$WORK/reader-v3.pth" --out "$WORK/run"
(cd "$WORK/run" && sha256sum -c "$MODEL/inkfond_held0841_A.safetensors.sha256")
```

Preparation writes `raw.npy`, `label.png` and `valid.png` per winding and checks all six SHA-256 values.
The trainer checks these inputs again. It writes the last state to `run/inkfond_held0841_A.safetensors`,
the 30 sampled losses and gradient norms to `run/curve.json`, and the schedule digest, reload error and
weight SHA-256 to `run/done.json`. Use a new run directory for each training run.

To start from the prepared data instead, use the following commands **in place of the preparation command**.
The two training archives together occupy 1.19 GB. The three PHerc0841 archives are needed only for the
held-out evaluation.

```bash
ASSETS="$WORK/assets"
mkdir -p "$ASSETS"
gh release download review-assets-v1 --pattern 'inkfond_1447_*.zip' --dir "$ASSETS"
for name in 1447_w058 1447_w060; do
    (cd "$ASSETS" && grep -F "  inkfond_${name}.zip" "$T/asset-SHA256SUMS" | sha256sum -c -)
    python -m zipfile -e "$ASSETS/inkfond_${name}.zip" "$WORK/data/$name"
done
```

The original program was extended for other experiments after this run. On an RTX A6000, the reconstructed
arm-A trainer ran all 1,500 updates in 490 s and reproduced the submitted safetensors file byte for byte. [Procedure and source differences](train/RECOVERY.md) · [Rerun, timing and comparisons](train/VERIFICATION.md)

## Submission inference

`infer_inkfond_held0841_A.py` runs the model on a CT stack rendered along a mesh, as was done for submissions 05 and 06:
17 planes resampled at 8.64 µm around the surface, Reader V3's architecture and pre-processing with the parameters of
this file, 384-px tiles with overlap 0.5, Hann blending, mean of the four mirror flips, map resized back to one pixel
per voxel. It reuses `reproduce/src/readerv3.py` and the public `vesuvius` package (ScrollPrize/villa,
`vesuvius/src` at the commit pinned in `reproduce/README.md`) and runs in the environment of
`reproduce/requirements.txt` (which includes `safetensors` and `opencv-python-headless`).

```bash
python "$MODEL/infer_inkfond_held0841_A.py" STACK.npy "$WORK/OUT" \
    --weights "$WORK/run/inkfond_held0841_A.safetensors" \
    --base "$WORK/reader-v3.pth" --device cuda --faces read,reversed
# -> OUT_read.npz (reading order) and OUT_reversed.npz (control: planes in reversed depth order); float16 'array', NaN off the surface
```

`STACK.npy` is a (D, H, W) uint8 stack, one pixel per voxel (9.362 µm), plane index increasing into the papyrus, plane
D // 2 on the surface, D ≥ 17 (`reproduce/src/render_stack.py` renders such a stack from a
tifxyz mesh and the public volume). The command above uses fp16 on CUDA. For CPU inference use `--device cpu` (fp32).

[Full commands for the submitted X5c window, starting from the public CT](train/SUBMISSION05.md) · [Held-out PHerc0841 evaluation](train/HELDOUT.md)

**Check.** Run on the CPU (75 s, 2.5 GB of RAM) on a 1000 × 1000 px crop of the CT stack of submission 06, inside the
window of its image, the script agrees with the map of the original GPU run on the whole chart: correlation 0.991 and
the same side of 0.5 for 98.4 % of the pixels, away from the crop borders (for comparison, the Reader V3 map of the same
chart correlates at 0.934 with that map). It is not bit-identical: the tiles fall at other positions in a crop, and the original ran in fp16 on a GPU
with a channels-last memory layout.
