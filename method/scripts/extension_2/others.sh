#!/bin/bash
# others.sh TAG : the three other frozen readers (tube384, u3d256, TRACE) in both plane orders on a window (stack re-rendered from the chart, deleted at the end)
S=/dev/shm/pommeret_fable0358_geom/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; cd /dev/shm/pommeret_fable0358_geom; T=$1
until grep -q "WIN_CHAIN_DONE $T" logs/p2_${T%2}.log; do sleep 10; done
$PY $S/render_par.py keep/${T}_chart.npz keep/${T}_stackO.npy --half 12 --proc 8 | tail -1
$S/gpu_infer.sh keep/${T}_stackO.npy maps $T --centre 12 --batch 2 --models tube,u3d,trace --faces reverse,forward 2>&1 | grep "MAP_DONE\|rror"
rm -f keep/${T}_stackO.npy; echo OTHERS_DONE $T
