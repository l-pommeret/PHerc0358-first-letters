#!/bin/bash
# wall_band.sh TRACES.npz KEY V NAME : extruded reference chart around one traced section, thick slab, peel, stack, Reader V3
set -e
P=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts; T=/dev/shm/pommeret_fable0358_3; M=/workdir/pommeret/ink0306/prix_out/fable0358_3/maps
TR=$1; KEY=$2; V=$3; NAME=$4
$P $S/wall_ref1.py $TR $KEY $T/${NAME}_chart.npz $((V-200)),$((V+200)) 1650
W=$($P -c "import numpy as np; print(int(np.load('$T/${NAME}_chart.npz')['u_len']))")
$P $S/render_field.py $T/${NAME}_chart.npz $T/${NAME}_thick.npy --half 56 | tail -1
$P $S/crossings.py $T/${NAME}_thick.npy $T/${NAME}_layers.npz | tail -1
$P $S/peel.py $T/${NAME}_layers.npz $T/${NAME}_peel.npz --seed 200,$((W-40)),56 --minpx 2500 --maxsurf 80 | tail -1
IDS=$($P $S/wall_pick.py $T/${NAME}_peel.npz 200 56); echo "surfaces on the traced line: $IDS"
$P $S/surfstack.py $T/${NAME}_thick.npy $T/${NAME}_layers.npz $T/${NAME}_peel.npz $IDS $T/${NAME}S --margin 40 | tail -2
CUDA_VISIBLE_DEVICES=1 $P $S/infer_stack.py $T/${NAME}S_stack.npy $M ${NAME} --centre 12 --models rv3 --faces reverse,forward --offsets 0 | grep MAP_DONE
rm -f $T/${NAME}_thick.npy $T/${NAME}_layers.npz
echo "BAND_DONE $NAME"
