#!/bin/bash
# chain_auto.sh MESH.tifxyz SEED_Z,Y,X NAME : thick slab -> all top faces -> peel from the seed -> re-centred stack -> fibre angle -> rotation -> readers
MESH=$1; SEED=$2; NAME=$3
cd /workdir/pommeret/ink0306/prix_out/fable0358_2
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; SD=/people/pommeret/vesuvius/agents/fable0358_2/scripts; T=/dev/shm/pommeret_fable0358_2
export PYTHONDONTWRITEBYTECODE=1
nice -n 5 $PY -B $SD/render_thick.py $MESH $T/${NAME}_thick.npy --half 48 --seed $SEED || exit 1
SP=$($PY -B -c "import numpy as np; g=np.load('$T/${NAME}_thick_geom.npz'); print('%d,%d,48' % tuple(g['seed_pixel']))")
nice -n 5 $PY -B $SD/crossings.py $T/${NAME}_thick.npy $T/${NAME}_layers.npz || exit 1
nice -n 5 $PY -B $SD/peel.py $T/${NAME}_layers.npz $T/${NAME}_peel.npz --seed $SP --minpx 6000 --grid 60 --maxsurf 1 || exit 1
nice -n 5 $PY -B $SD/surfstack.py $T/${NAME}_thick.npy $T/${NAME}_layers.npz $T/${NAME}_peel.npz 1 $T/${NAME}1 || exit 1
ANG=$($PY -B $SD/fibangle.py $T/${NAME}1_stack.npy | grep "estimate on stack" | awk '{print $4}')
echo "FIBRE_ANGLE $ANG"
nice -n 5 $PY -B $SD/rotate_stack.py $T/${NAME}1_stack.npy $T/${NAME}1_geom.npz $T/${NAME}_thick_geom.npz $ANG $T/${NAME}R1 || exit 1
CUDA_VISIBLE_DEVICES=1 nice -n 5 $PY -B $SD/infer_stack.py $T/${NAME}R1_stack.npy maps ${NAME}R1 --centre 12 --models rv3 --faces reverse,forward --offsets=0
CUDA_VISIBLE_DEVICES=1 nice -n 5 $PY -B $SD/infer_stack.py $T/${NAME}R1_stack.npy maps ${NAME}R1 --centre 12 --models tube --faces reverse --offsets=0
rm -f $T/${NAME}_thick.npy $T/${NAME}_layers.npz
echo CHAIN_DONE
