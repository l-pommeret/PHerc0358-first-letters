#!/bin/bash
cd /workdir/pommeret/ink0306/prix_out/fable0358_2
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; SD=/people/pommeret/vesuvius/agents/fable0358_2/scripts; T=/dev/shm/pommeret_fable0358_2
export PYTHONDONTWRITEBYTECODE=1
until grep -q EXIT logs/render_X2.log; do sleep 10; done
nice -n 5 $PY -B $SD/crossings.py $T/X2_thick.npy $T/X2_layers.npz || exit 1
nice -n 5 $PY -B $SD/peel.py $T/X2_layers.npz $T/X2_peel.npz --seed 2460,2660,48 --minpx 6000 --grid 60 --maxsurf 1 || exit 1
nice -n 5 $PY -B $SD/surfstack.py $T/X2_thick.npy $T/X2_layers.npz $T/X2_peel.npz 1 $T/X2S || exit 1
nice -n 5 $PY -B $SD/rotate_stack.py $T/X2S_stack.npy $T/X2S_geom.npz $T/X2_chart.npz 42.41371536254883 $T/X2R || exit 1
export CUDA_VISIBLE_DEVICES=1
nice -n 5 $PY -B $SD/infer_stack.py $T/X2R_stack.npy maps X2R --centre 12 --models rv3 --faces reverse,forward --offsets=0
echo CHAIN_DONE
