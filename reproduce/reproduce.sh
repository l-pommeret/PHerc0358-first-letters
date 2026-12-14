#!/usr/bin/env bash
# reproduce.sh [X5|W2]
#   X5 (default): regenerates the submitted image of version 2 (mesh PHerc0358_siteB_X5, 2026-11-11) and its four controls
#                 from public inputs only: the public CT volume 20250821151737 (downloaded chunk by chunk), the public Reader V3
#                 weights (sha256 checked), the public `vesuvius` package (ScrollPrize/villa) and the submitted mesh; then
#                 compares them pixel by pixel with the submitted PNG files (expected: identical).
#   W2:           the same steps on the mesh of version 1 (PHerc0358_fable_gauche_W2, 2026-11-10, superseded). That image was
#                 computed on a finer geometry than its exported mesh, so this gives a close but not identical image; the
#                 comparison reports by how much (see README.md).
#
# Environment (all optional):
#   WORK_DIR            working folder (default: ./repro_work in the current directory); every step is resumable
#   CT_CACHE            CT chunk cache (default: $WORK_DIR/ct_cache), 2.9 GB for X5
#   READER_V3_WEIGHTS   path of reader-v3.pth (default: $WORK_DIR/weights/reader-v3.pth, downloaded if missing)
#   VILLA_SRC           path of villa's `vesuvius/src` at the pinned commit (default: fetched with git into $WORK_DIR/villa)
#   PYTHON              Python interpreter with requirements.txt installed (default: python3)
#   RENDER_PROCS        CPU processes for the CT stack (default: 6)
#   FONT_DIR            folder with DejaVuSans.ttf and DejaVuSans-Bold.ttf (default: ./fonts, the files used for the submission)
#   GPU_MEM_GIB         cap on the GPU memory used by the model (default: 9.5)
#   CUDA_VISIBLE_DEVICES  which GPU to use (one GPU is enough)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"                       # the root of the repository
WHICH="${1:-X5}"
case "$WHICH" in X5|W2) ;; *) echo "usage: $0 [X5|W2]"; exit 2;; esac
WORK_DIR="${WORK_DIR:-$PWD/repro_work}"; mkdir -p "$WORK_DIR"; WORK_DIR="$(cd "$WORK_DIR" && pwd)"
export CT_CACHE="${CT_CACHE:-$WORK_DIR/ct_cache}"
WEIGHTS="${READER_V3_WEIGHTS:-$WORK_DIR/weights/reader-v3.pth}"
PY="${PYTHON:-python3}"
PROCS="${RENDER_PROCS:-6}"
export FONT_DIR="${FONT_DIR:-$HERE/fonts}"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$WORK_DIR/tmp" XDG_CACHE_HOME="$WORK_DIR/tmp" TMPDIR="$WORK_DIR/tmp"
mkdir -p "$WORK_DIR/tmp"
VILLA_COMMIT=ccb431818fa68059138f2c964ae299fc474ff116
SRC="$HERE/src"
LOG="$WORK_DIR/reproduce_$WHICH.log"
step() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
for f in DejaVuSans.ttf DejaVuSans-Bold.ttf; do [ -f "$FONT_DIR/$f" ] || { echo "missing font $FONT_DIR/$f (set FONT_DIR)"; exit 2; }; done

# ---------------------------------------------------------------- 0. code and weights
if [ -z "${VILLA_SRC:-}" ]; then
  VILLA_SRC="$WORK_DIR/villa/vesuvius/src"
  if [ ! -f "$VILLA_SRC/vesuvius/ink_detection/inference/infer.py" ]; then
    step "fetching vesuvius/src of ScrollPrize/villa at $VILLA_COMMIT"
    rm -rf "$WORK_DIR/villa"; git init -q "$WORK_DIR/villa"
    git -C "$WORK_DIR/villa" remote add origin https://github.com/ScrollPrize/villa.git
    git -C "$WORK_DIR/villa" sparse-checkout set vesuvius/src
    git -C "$WORK_DIR/villa" fetch -q --depth 1 --filter=blob:none origin "$VILLA_COMMIT"
    git -C "$WORK_DIR/villa" checkout -q FETCH_HEAD
  fi
fi
export VILLA_SRC
step "$WHICH: villa source $VILLA_SRC"
$PY "$SRC/fetch_weights.py" "$WEIGHTS" 2>&1 | tee -a "$LOG"

# ---------------------------------------------------------------- 1-5. chart, CT, stack, Reader V3, means (common to X5 and W2)
if [ "$WHICH" = X5 ]; then
  NAME=PHerc0358_siteB_X5; TAG=XJ; FINAL="$ROOT/submissions/03_2026-11-11_X5"; MESH="$FINAL/$NAME.tifxyz"
  PASSES="reverse:0,forward:0,reverse:-2,reverse:2,reverse:0:r90,reverse:0:shuffle,forward:-2,forward:2,forward:0:r90"
else
  NAME=PHerc0358_fable_gauche_W2; TAG=Wv2; FINAL="$ROOT/submissions/01_2026-11-10_W2"; MESH="$FINAL/$NAME.tifxyz"
  PASSES="reverse:0,forward:0,reverse:-2,reverse:2,reverse:0:r90,reverse:0:shuffle"
fi
IN="$HERE/inputs/$WHICH"; W="$WORK_DIR/$WHICH"
mkdir -p "$W/maps" "$W/images/controls" "$W/specs"
t0=$(date +%s)
if [ ! -f "$W/${TAG}_meshchart.npz" ]; then
  step "1/7 chart (1 pixel per voxel) from the submitted mesh $MESH"
  $PY "$SRC/mesh2chart.py" "$MESH" "$W/${TAG}_meshchart.npz" 2>&1 | tee -a "$LOG"
fi
if [ ! -f "$W/fetch.done" ]; then
  step "2/7 download of the CT chunks needed (public S3 bucket, level 0) into $CT_CACHE"
  $PY "$SRC/render_stack.py" "$W/${TAG}_meshchart.npz" "$W/${TAG}_stack.npy" --half 12 --fetch-only 2>&1 | tee -a "$LOG"
  touch "$W/fetch.done"
fi
if [ ! -f "$W/stack.done" ]; then
  step "3/7 CT stack of 25 planes along the mesh normal ($PROCS processes)"
  $PY "$SRC/render_stack.py" "$W/${TAG}_meshchart.npz" "$W/${TAG}_stack.npy" --half 12 --proc "$PROCS" 2>&1 | { grep -v '^BLOCK' || true; } | tee -a "$LOG"
  touch "$W/stack.done"
fi
step "4/7 Reader V3, frozen: the 4 passes of the submitted image and the control passes (GPU)"
$PY "$SRC/infer_passes.py" "$W/${TAG}_stack.npy" "$W/maps" "$TAG" "$WEIGHTS" --centre 12 --passes "$PASSES" 2>&1 | tee -a "$LOG"
step "5/7 mean of the 4 passes of the submitted image (and of the 4 reversed-order passes, control of X5)"
$PY "$SRC/consensus.py" "$W/maps" "$TAG" "$W/${TAG}_meshchart.npz" 2>&1 | tee -a "$LOG"

# ---------------------------------------------------------------- 6. images
fill() { sed -e "s#@MESH@#$MESH#g" -e "s#@INPUTS@#$IN#g" -e "s#@WORK@#$W#g" "$1" > "$W/specs/$(basename "$1")"; }
if [ "$WHICH" = X5 ]; then
  $PY "$SRC/check_signs.py" "$W/maps/${TAG}_cons_rv3tta.npz" "$IN/${NAME}_signdef.json" "$IN/${NAME}_signs_zone.json" 2>&1 | tee -a "$LOG"
  step "6/7 images: the submitted image and its controls"
  for s in "$IN"/specs/*.json; do
    fill "$s"; b=$(basename "$s" .json)
    $PY "$SRC/make_exam_image.py" "$W/specs/$b.json" > "$W/specs/$b.log" 2>&1 || { cat "$W/specs/$b.log"; exit 1; }
    echo "  $b.png" | tee -a "$LOG"
  done
  CTL="control_reversed_depth_order control_reversed_depth_order_mean_of_4 control_permuted_planes single_pass"; SEP=__
else
  $PY "$SRC/chart2sgeom.py" "$W/${TAG}_meshchart.npz" "$W/${TAG}_mesh_geom.npz"
  step "6/7 images: the image of version 1 and its controls, from the mesh alone"
  for s in "$IN"/specs/*.json; do
    fill "$s"; b=$(basename "$s" .json)
    $PY "$SRC/make_submission_image_v1.py" "$W/specs/$b.json" > "$W/specs/$b.log" 2>&1 || { cat "$W/specs/$b.log"; exit 1; }
    echo "  $b.png" | tee -a "$LOG"
  done
  CTL="control_reversed_depth control_shuffled_planes single_pass"; SEP=_
fi

# ---------------------------------------------------------------- 7. comparison
step "7/7 comparison with the submitted files"
PAIRS=("$W/images/$NAME.png=$FINAL/$NAME.png")
for c in $CTL; do PAIRS+=("$W/images/controls/${NAME}${SEP}$c.png=$FINAL/controls/${NAME}${SEP}$c.png"); done
$PY "$SRC/compare.py" "$W/compare_report.md" "${PAIRS[@]}" 2>&1 | tee -a "$LOG"
if [ "$WHICH" = W2 ]; then
  echo "Version 1 is regenerated from its mesh only approximately (its ink map was computed on a finer geometry that was not kept): see README.md." | tee -a "$LOG" "$W/compare_report.md"
fi
step "done in $(( ($(date +%s) - t0) / 60 )) min; images in $W/images, report in $W/compare_report.md"
