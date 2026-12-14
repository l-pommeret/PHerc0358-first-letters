#!/bin/bash
# chain_read.sh TAG : frozen Reader V3 on /dev/shm/.../TAG_stack.npy (25 planes, interface at 12) with procedure controls, then consensus
set -e
cd /dev/shm/pommeret_fable0358_plaque
S=/people/pommeret/vesuvius/agents/fable0358_plaque/scripts; T=$1
G="$S/gpu_infer.sh ${T}_stack.npy maps $T --centre 12"
$G --models rv3 --faces reverse,forward --offsets 0 > logs/infer_$T.log 2>&1
$G --models rv3 --faces reverse --offsets=-2,2 >> logs/infer_$T.log 2>&1
$G --models rv3 --faces reverse --rot90 >> logs/infer_$T.log 2>&1
$G --models rv3 --faces reverse --shuffle >> logs/infer_$T.log 2>&1
/people/pommeret/vesuvius/venv-ink-leguin/bin/python $S/consensus.py $T >> logs/infer_$T.log 2>&1
echo RV3_DONE $T >> logs/infer_$T.log
