#!/bin/bash
# run_missing_c.sh : passes of X5c that failed when other users filled the GPU memory (u3d256 and TRACE, both plane orders, whole chart), then the maps that depend on them.
# gpu_infer.sh waits for free memory; infer_stack.py skips the maps that already exist; the whole attempt is repeated (up to 40 times, 45 s apart) until the four maps exist,
# because another user's job can take the memory between the check and the allocation.
S=/people/pommeret/vesuvius/agents/fable0358_x5b/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; B=/dev/shm/pommeret_fable0358_x5b; export X5B_BASE=$B/x5c; cd $X5B_BASE
: > logs/readers_missing.log
for i in $(seq 1 40); do
  if [ -f maps/XK_u3d_o+00_reverse.npz ] && [ -f maps/XK_u3d_o+00_forward.npz ] && [ -f maps/XK_trace_o+00_reverse.npz ] && [ -f maps/XK_trace_o+00_forward.npz ]; then break; fi
  echo "attempt $i $(date +%H:%M:%S)" >> logs/readers_missing.log
  $S/gpu_infer.sh keep/XK_stack.npy maps XK --centre 12 --models u3d,trace --faces reverse,forward >> logs/readers_missing.log 2>&1
  sleep 45
done
$PY $S/consensus.py XK >> logs/readers_missing.log 2>&1
echo MISSING_READERS_DONE
