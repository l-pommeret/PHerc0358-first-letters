#!/bin/bash
# run_readers.sh TAG : frozen readers and procedure controls on keep/TAG_stack.npy (25 planes rendered from the mesh alone), same passes as the image of X5 (x3_chain.sh of fable0358_x5)
S=/people/pommeret/vesuvius/agents/fable0358_x5b/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; cd ${X5B_BASE:-/dev/shm/pommeret_fable0358_x5b}; T=$1
G="$S/gpu_infer.sh keep/${T}_stack.npy maps $T --centre 12"
$G --models rv3 --faces reverse,forward --offsets 0
$G --models rv3 --faces reverse --offsets=-2,2
$G --models rv3 --faces reverse --rot90
$G --models rv3 --faces reverse --shuffle
$PY $S/consensus.py $T
echo RV3_DONE $T
$G --models rv3 --faces forward --offsets=-2,2
$G --models rv3 --faces forward --rot90
$G --models rv3 --faces reverse --offsets=-4,4
$G --models tube,u3d,trace --faces reverse,forward
$PY $S/consensus.py $T
echo FINAL_CHAIN_DONE $T
