#!/bin/bash
cd /workdir/pommeret/ink0306/prix_out/fable0358_2
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; SD=/people/pommeret/vesuvius/agents/fable0358_2/scripts; T=/dev/shm/pommeret_fable0358_2
export PYTHONDONTWRITEBYTECODE=1
until grep -q EXIT logs/render_BL.log; do sleep 10; done
nice -n 5 $PY -B $SD/crossings.py $T/BL_thick.npy $T/BL_layers.npz || exit 1
nice -n 5 $PY -B $SD/peel.py $T/BL_layers.npz $T/BL_peel.npz --seed 2760,2860,48 --minpx 6000 --grid 60 || exit 1
nice -n 5 $PY -B $SD/surfstack.py $T/BL_thick.npy $T/BL_layers.npz $T/BL_peel.npz 1 $T/L1 || exit 1
export CUDA_VISIBLE_DEVICES=1
nice -n 5 $PY -B $SD/infer_stack.py $T/L1_stack.npy maps L1 --centre 12 --models rv3 --faces reverse,forward --offsets=0
nice -n 5 $PY -B $SD/infer_stack.py $T/L1_stack.npy maps L1 --centre 12 --models tube --faces reverse --offsets=0
echo CHAIN_DONE
