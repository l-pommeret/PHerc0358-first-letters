#!/bin/bash
cd /workdir/pommeret/ink0306/prix_out/fable0358_2
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; SC=/people/pommeret/vesuvius/agents/fable0358_2/scripts/infer_stack.py
export CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1
T=/dev/shm/pommeret_fable0358_2
nice -n 5 $PY -B $SC $T/ctl_nhm_c001.npy maps ctl_nhm_c001 --centre 12 --models rv3 --faces reverse,forward --offsets=0
nice -n 5 $PY -B $SC $T/ctl_nhm_c001.npy maps ctl_nhm_c001 --centre 12 --models rv3 --faces reverse --offsets=0 --shuffle
nice -n 5 $PY -B $SC $T/ctl_nhm_c001.npy maps ctl_nhm_c001 --centre 12 --models tube,u3d,trace --faces reverse --offsets=0
for n in nhm_c000 hz2_c037 a003t11_c001 a004t12_c000 hz1_c018; do
nice -n 5 $PY -B $SC $T/ctl_$n.npy maps ctl_$n --centre 12 --models rv3,tube --faces reverse --offsets=0
done
nice -n 5 $PY -B $SC $T/ctl_hz2_c037.npy maps ctl_hz2_c037 --centre 12 --models u3d,trace --faces reverse --offsets=0
echo QUEUE_DONE
