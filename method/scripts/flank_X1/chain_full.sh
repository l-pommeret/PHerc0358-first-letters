#!/bin/bash
# chain_full.sh NAME STATE : joined surface, labels/audit, all readers and controls, texture, fibre map
cd /workdir/pommeret/ink0306/prix_out/fable0358_flanc; S=/people/pommeret/vesuvius/agents/fable0358_flanc/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python
$S/chain_union.sh $1 $2 || exit 1
$PY $S/transfer.py $1 > logs/transfer_$1.log 2>&1
$PY $S/fibmap.py keep/$1_stack.npy keep/$1_fib.npz 13 160
$S/readall.sh $1
$S/tex.sh $1
echo CHAIN_FULL_DONE $1
