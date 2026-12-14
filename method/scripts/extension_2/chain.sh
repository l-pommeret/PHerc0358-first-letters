#!/bin/bash
# chain.sh TAG [full] [others] : keep/TAG_state.npz -> chart (holes < 24 px filled, new part smoothed 3 px) -> 25-plane stack rendered from the chart alone ->
#   CT plane under the face, exposure -> Reader V3 in read order, inverted order (control), permuted planes (control) ;
#   full: offsets +-2, 90-degree input, +-4, consensus ; others: tube384, u3d256, TRACE in both orders. The stack is deleted at the end.
S=/dev/shm/pommeret_fable0358_geom/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; cd /dev/shm/pommeret_fable0358_geom; T=$1; mkdir -p maps
$PY $S/mkchart.py keep/${T}_state.npz keep/${T}_chart.npz --smooth 3 | tail -1
$PY $S/render_par.py keep/${T}_chart.npz keep/${T}_stack.npy --half 12 --proc 10 | tail -1
$PY -c "
import numpy as np; st = np.load('keep/${T}_stack.npy', mmap_mode='r'); np.save('keep/${T}_ct.npy', ((st[13].astype(np.uint16) + st[14]) // 2).astype(np.uint8))"
$PY $S/expo.py $T
G="$S/gpu_infer.sh keep/${T}_stack.npy maps $T --centre 12 --batch 2"
$G --models rv3 --faces reverse,forward --offsets 0 2>&1 | grep "MAP_DONE\|rror"
$G --models rv3 --faces reverse --shuffle 2>&1 | grep "MAP_DONE\|rror"
if [ "$2" == "full" ]; then
$G --models rv3 --faces reverse --offsets=-2,2 2>&1 | grep "MAP_DONE\|rror"
$G --models rv3 --faces reverse --rot90 2>&1 | grep "MAP_DONE\|rror"
$G --models rv3 --faces reverse --offsets=-4,4 2>&1 | grep "MAP_DONE\|rror"
$PY $S/consensus.py $T | tail -2
[ "$3" == "others" ] && $G --models tube,u3d,trace --faces reverse,forward 2>&1 | grep "MAP_DONE\|rror"
fi
rm -f keep/${T}_stack.npy
echo WIN_CHAIN_DONE $T
