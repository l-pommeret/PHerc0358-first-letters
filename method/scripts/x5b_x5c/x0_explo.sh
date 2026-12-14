#!/bin/bash
# x0_explo.sh "<block ids>" : EXPLORATION reading variant (not X5b, not for submission): X5 read on the followed face in every listed candidate block (the first id must be the block of sign 6)
S=/people/pommeret/vesuvius/agents/fable0358_x5b/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; B=/dev/shm/pommeret_fable0358_x5b; E=$B/explo
mkdir -p $E/keep $E/private $E/maps $E/logs; for f in A_chart.npz DEV_100.npz E_chart.npz E_track.npz; do ln -sf $B/keep/$f $E/keep/$f; done; ln -sf $B/private/deviation_blocks_100.json $E/private/deviation_blocks_100.json
cd $E
$PY $S/d0_correction.py $1 > logs/d0.log 2>&1 || exit 1
$PY $S/x1_explo_stack.py > logs/stack.log 2>&1 || exit 1
G="$S/gpu_infer.sh keep/XE_stack.npy maps XE --centre 12"
$G --models rv3 --faces reverse,forward --offsets 0 > logs/infer.log 2>&1
$G --models rv3 --faces reverse --offsets=-2,2,-4,4 >> logs/infer.log 2>&1
$G --models rv3 --faces reverse --rot90 >> logs/infer.log 2>&1
$G --models rv3 --faces reverse --shuffle >> logs/infer.log 2>&1
$G --models tube,u3d --faces reverse,forward >> logs/infer.log 2>&1
echo EXPLO_DONE
