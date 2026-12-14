#!/bin/bash
cd /workdir/pommeret/ink0306/prix_out/fable0358_2
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; SC=/people/pommeret/vesuvius/agents/fable0358_2/scripts/infer_stack.py
export CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1
ST=/dev/shm/pommeret_fable0358_2/F1_stack.npy
nice -n 5 $PY -B $SC $ST maps F1 --centre 12 --models rv3 --faces reverse,forward --offsets=0
nice -n 5 $PY -B $SC $ST maps F1 --centre 12 --models tube --faces reverse --offsets=0
nice -n 5 $PY -B $SC $ST maps F1 --centre 12 --models rv3 --faces reverse --offsets=0 --shuffle
nice -n 5 $PY -B $SC $ST maps F1 --centre 12 --models rv3 --faces reverse --offsets=-2,2
nice -n 5 $PY -B $SC $ST maps F1 --centre 12 --models rv3 --faces reverse --offsets=0 --rot90
nice -n 5 $PY -B $SC $ST maps F1 --centre 12 --models u3d,trace --faces reverse --offsets=0
nice -n 5 $PY -B $SC $ST maps F1 --centre 12 --models rv3 --faces reverse,forward --offsets=-4,4
echo QUEUE_DONE
