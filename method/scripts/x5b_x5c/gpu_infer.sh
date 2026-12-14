#!/bin/bash
# gpu_infer.sh <args for infer_stack.py> : run on the least-loaded GPU (one process at a time through the script's own lock).
# The machine is shared: wait (up to 60 min, look every 20 s) until one GPU has at least GPU_NEED_MIB free (default 2300, 6500 for u3d256 and TRACE), so that a pass does not die of memory when other users fill the cards.
case " $* " in *u3d*|*trace*) DEF=6500;; *) DEF=2300;; esac      # measured peaks: Reader V3 and tube384 2.2 GiB (3.2 with the framework), u3d256 and TRACE 4.6 GiB
NEED=${GPU_NEED_MIB:-$DEF}
for i in $(seq 1 180); do
  L=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '{print $1, $3-$2}' | sort -k2 -n -r | head -1)
  G=${L%% *}; FREE=${L##* }
  if [ "$FREE" -ge "$NEED" ]; then break; fi
  sleep 20
done
echo "GPU $G free ${FREE} MiB (needed $NEED)" >&2
export CUDA_VISIBLE_DEVICES=$G
exec /people/pommeret/vesuvius/venv-ink-leguin/bin/python /people/pommeret/vesuvius/agents/fable0358_x5b/scripts/infer_stack.py "$@"
