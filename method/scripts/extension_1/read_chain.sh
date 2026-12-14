#!/bin/bash
# read_chain.sh TAG [full] : keep/TAG_chart.npz -> keep/TAG_stack.npy (25 planes) -> frozen readers with their controls in maps/
S=/people/pommeret/vesuvius/agents/fable0358_deroule/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; cd /dev/shm/pommeret_fable0358_deroule; T=$1
[ -f keep/${T}_stack.npy ] || $PY $S/render_par.py keep/${T}_chart.npz keep/${T}_stack.npy --half 12 --proc 10 | tail -1
G="$S/gpu_infer.sh keep/${T}_stack.npy maps $T --centre 12"
$G --models rv3 --faces reverse,forward --offsets 0 | grep MAP_DONE
$G --models rv3 --faces reverse --shuffle | grep MAP_DONE
if [ "$2" == "full" ]; then
$G --models rv3 --faces reverse --offsets=-2,2 | grep MAP_DONE
$G --models rv3 --faces reverse --rot90 | grep MAP_DONE
$G --models rv3 --faces reverse,forward --offsets=-4,4 | grep MAP_DONE
$G --models tube,u3d,trace --faces reverse,forward | grep MAP_DONE
$PY $S/consensus.py $T
fi
echo CHAIN_DONE $T
