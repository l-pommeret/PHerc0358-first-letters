#!/bin/bash
# others.sh TAG : the three other frozen readers (tube384, u3d256, TRACE), both plane orders, on a window whose chart exists (the stack is rendered again, then deleted)
S=/people/pommeret/vesuvius/agents/fable0358_deroule/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; cd /dev/shm/pommeret_fable0358_deroule; T=$1
$PY $S/render_par.py keep/${T}_chart.npz keep/${T}_stack.npy --half 12 --proc 10 | tail -1
$S/gpu_infer.sh keep/${T}_stack.npy maps $T --centre 12 --batch 2 --models tube,u3d,trace --faces reverse,forward 2>&1 | grep "MAP_DONE\|rror"
rm -f keep/${T}_stack.npy; echo OTHERS_DONE $T
