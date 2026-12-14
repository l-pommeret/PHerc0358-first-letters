#!/bin/bash
# bt_one.sh NAME STATE CERT PATCH ROI : one ordered-return test of the grid (6 iterations, production settings) ; result appended to private/bt_grid.jsonl
S=/people/pommeret/vesuvius/agents/fable0358_deroule/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; cd /dev/shm/pommeret_fable0358_deroule
$PY $S/mkpatch.py $2 states/$1.npz $4 "$5" --cert $3 --crop > tmp/$1.log 2>&1 || exit 0
MAXRUN=10 NPROC=3 RELAX=2 $PY $S/grow.py loop states/$1.npz states/$1 $1 6 36 160 1.0 1 3.0 >> tmp/$1.log 2>&1
$PY $S/bt_eval.py $1 | tail -1 | sed "s/^{/{\"patch\": \"$4\", /" >> /workdir/pommeret/ink0306/prix_out/fable0358_deroule/private/bt_grid.jsonl
rm -f states/$1.npz states/$1_pre.npz states/$1_last.npz
