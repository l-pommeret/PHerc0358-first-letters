#!/bin/bash
S=/dev/shm/pommeret_fable0358_geom/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; cd /dev/shm/pommeret_fable0358_geom; N=$1
$PY $S/render_par.py keep/${N}_chart.npz keep/${N}_stack.npy --half 28 --proc 6 | tail -1
$S/gpu_infer.sh keep/${N}_stack.npy maps $N --centre 28 --batch 2 --models rv3 --faces reverse --offsets=-16,-12,-8,-4,0,4,8,12,16 2>&1 | grep "MAP_DONE\|rror"
$S/gpu_infer.sh keep/${N}_stack.npy maps $N --centre 28 --batch 2 --models rv3 --faces forward --offsets=0 2>&1 | grep "MAP_DONE\|rror"
rm -f keep/${N}_stack.npy; echo SWEEP_DONE $N
