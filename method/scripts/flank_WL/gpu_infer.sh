#!/bin/bash
# gpu_infer.sh <args for infer_stack.py> : run on the least-loaded GPU (one process at a time through the script's own lock)
G=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$G
exec /people/pommeret/vesuvius/venv-ink-leguin/bin/python /people/pommeret/vesuvius/agents/fable0358_avantbeta/scripts/infer_stack.py "$@"
