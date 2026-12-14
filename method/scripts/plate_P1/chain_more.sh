#!/bin/bash
# chain_more.sh TAG : other frozen readers and extra depths / controls on TAG_stack.npy
set -e
cd /dev/shm/pommeret_fable0358_plaque
S=/people/pommeret/vesuvius/agents/fable0358_plaque/scripts; T=$1
G="$S/gpu_infer.sh ${T}_stack.npy maps $T --centre 12"
$G --models tube,u3d,trace --faces reverse,forward > logs/infer2_$T.log 2>&1
$G --models rv3 --faces reverse --offsets=-4,4 >> logs/infer2_$T.log 2>&1
$G --models rv3 --faces forward --offsets=-2,2 >> logs/infer2_$T.log 2>&1
$G --models rv3 --faces forward --rot90 >> logs/infer2_$T.log 2>&1
/people/pommeret/vesuvius/venv-ink-leguin/bin/python $S/consensus.py $T >> logs/infer2_$T.log 2>&1
echo MORE_DONE $T >> logs/infer2_$T.log
