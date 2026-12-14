#!/bin/bash
# depth_sweep.sh TAG y0 y1 x0 x1 NAME : Reader V3 (read order) with its 17 planes shifted from -16 to +16 voxels around the surface of window TAG in a chart box
# (negative = towards the air). A mark of the face holds around 0 ; ink of a lamella lying above answers best at a negative offset.
S=/dev/shm/pommeret_fable0358_geom/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; cd /dev/shm/pommeret_fable0358_geom; T=$1; N=$6
$PY - <<PYEOF
import numpy as np
c = np.load('keep/${T}_chart.npz'); w = c['win']; sl = (slice($2 - w[0], $3 - w[0]), slice($4 - w[2], $5 - w[2]))
np.savez('keep/${N}_chart.npz', P=c['P'][(slice(None),) + sl], N=c['N'][(slice(None),) + sl], valid=c['valid'][sl], win=np.array([$2, $3, $4, $5]))
PYEOF
$PY $S/render_par.py keep/${N}_chart.npz keep/${N}_stack.npy --half 28 --proc 6 | tail -1
$S/gpu_infer.sh keep/${N}_stack.npy maps $N --centre 28 --batch 2 --models rv3 --faces reverse --offsets=-16,-12,-8,-4,0,4,8,12,16 2>&1 | grep "MAP_DONE\|rror"
rm -f keep/${N}_stack.npy; echo SWEEP_DONE $N
