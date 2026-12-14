#!/bin/bash
# readall.sh NAME [light] : frozen readers on keep/NAME_stack.npy (25 planes, centre 12) + procedure controls, then consensus
cd /workdir/pommeret/ink0306/prix_out/fable0358_flanc; S=/people/pommeret/vesuvius/agents/fable0358_flanc/scripts; N=$1
$S/gpu_infer.sh keep/${N}_stack.npy maps $N --centre 12 --models rv3 --faces reverse,forward
[ "$2" = "light" ] && { echo READ_LIGHT_DONE $N; exit 0; }
$S/gpu_infer.sh keep/${N}_stack.npy maps $N --centre 12 --models rv3 --faces reverse --offsets=-2,2
$S/gpu_infer.sh keep/${N}_stack.npy maps $N --centre 12 --models rv3 --faces reverse --rot90
$S/gpu_infer.sh keep/${N}_stack.npy maps $N --centre 12 --models rv3 --faces reverse --shuffle
$S/gpu_infer.sh keep/${N}_stack.npy maps $N --centre 12 --models tube,u3d,trace --faces reverse,forward
$S/gpu_infer.sh keep/${N}_stack.npy maps $N --centre 12 --models rv3 --faces reverse --offsets=-4,4
/people/pommeret/vesuvius/venv-ink-leguin/bin/python $S/consensus.py $N
echo READ_ALL_DONE $N
