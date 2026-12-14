#!/bin/bash
# bt_explo.sh NAME STATE PATCH ROI [ITERS] : ordered return test from a patch of an EXPLORATION state (no certification mask), production settings ; verdict printed
S=/people/pommeret/vesuvius/agents/fable0358_deroule/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; cd /dev/shm/pommeret_fable0358_deroule
$PY $S/mkpatch.py $2 states/$1.npz $3 "$4" --crop | tail -1
MAXRUN=10 NPROC=6 RELAX=2 $PY $S/grow.py loop states/$1.npz states/$1 $1 ${5:-10} 36 160 1.0 1 3.0 | grep "LOOP_DONE\|rror"
$PY $S/bt_eval.py $1 | tail -1; $PY $S/offsets.py states/$1_last.npz --new | tail -1
rm -f states/$1.npz states/$1_pre.npz
echo BT_EXPLO_DONE $1
