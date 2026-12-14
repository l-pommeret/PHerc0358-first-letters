#!/bin/bash
# others2.sh TAG MODELS : other frozen readers in both plane orders on a window
S=/dev/shm/pommeret_fable0358_geom/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; cd /dev/shm/pommeret_fable0358_geom; T=$1
$PY $S/render_par.py keep/${T}_chart.npz keep/${T}_stackO.npy --half 12 --proc 6 | tail -1
$S/gpu_infer.sh keep/${T}_stackO.npy maps $T --centre 12 --batch 1 --models $2 --faces reverse,forward 2>&1 | grep --line-buffered "MAP_DONE\|rror"
rm -f keep/${T}_stackO.npy; echo OTHERS_DONE $T
