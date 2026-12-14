#!/bin/bash
# x0_explo2.sh : EXPLORATION reading variant no. 2 (not a mesh, not for submission): X5 read on the followed face in ALL the 71 blocks where the face followed from the twelve signs
# is more than 3 voxels from the mesh (block 0 first: it carries the bay).  Question: does any mark of the image depend on the choice between the mesh and the followed face?
S=/people/pommeret/vesuvius/agents/fable0358_x5b/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; B=/dev/shm/pommeret_fable0358_x5b; E=$B/explo2
mkdir -p $E/keep $E/private $E/maps $E/logs; for f in A_chart.npz DEV_100.npz E_chart.npz E_track.npz; do ln -sf $B/keep/$f $E/keep/$f; done; ln -sf $B/private/deviation_blocks_100.json $E/private/deviation_blocks_100.json
cd $E
$PY $S/d0_correction.py $(seq -s ' ' 0 70) > logs/d0.log 2>&1 || exit 1
$PY $S/x1_explo_stack.py > logs/stack.log 2>&1 || exit 1
$PY - <<'P'
import numpy as np, os
C = np.load('keep/COR.npz'); np.savez_compressed('keep/COR_hs.npz', hs=C['hs'], w=C['w'], blab=C['blab'], bay=C['bay']); os.remove('keep/COR.npz')
P
G="$S/gpu_infer.sh keep/XE_stack.npy maps XE --centre 12"
$G --models rv3 --faces reverse,forward --offsets 0 > logs/infer.log 2>&1
$G --models rv3 --faces reverse --offsets=-2,2,-4,4 >> logs/infer.log 2>&1
$G --models rv3 --faces reverse --rot90 >> logs/infer.log 2>&1
$G --models rv3 --faces reverse --shuffle >> logs/infer.log 2>&1
$G --models u3d --faces reverse >> logs/infer.log 2>&1
echo EXPLO2_DONE
