#!/bin/bash
cd /workdir/pommeret/ink0306/prix_out/fable0358_2
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; SD=/people/pommeret/vesuvius/agents/fable0358_2/scripts; T=/dev/shm/pommeret_fable0358_2
export PYTHONDONTWRITEBYTECODE=1
nice -n 5 $PY -B $SD/render_thick.py /workdir/pommeret/ink0306/prix_out/siteb0358_sol/surfaces/C_curved_flat.tifxyz $T/C_thick.npy --half 48 --seed 10194,2767,2432 || exit 1
nice -n 5 $PY -B $SD/crossings.py $T/C_thick.npy $T/C_layers.npz || exit 1
nice -n 5 $PY -B $SD/peel.py $T/C_layers.npz $T/C_peel.npz --seed 1349,1282,48 --minpx 6000 --grid 60 || exit 1
nice -n 5 $PY -B $SD/surfstack.py $T/C_thick.npy $T/C_layers.npz $T/C_peel.npz 1 $T/C1 || exit 1
export CUDA_VISIBLE_DEVICES=1
nice -n 5 $PY -B $SD/infer_stack.py $T/C1_stack.npy maps C1 --centre 12 --models rv3 --faces reverse,forward --offsets=0
nice -n 5 $PY -B $SD/infer_stack.py $T/C1_stack.npy maps C1 --centre 12 --models tube --faces reverse --offsets=0
echo CHAIN_DONE
