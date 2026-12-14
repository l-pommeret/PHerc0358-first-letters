#!/bin/bash
# chain_read.sh TAG ROT [MODELS] : flat tifxyz surfaces/c2TAG_flat.tifxyz -> rotated chart -> slab +-20 -> snap to interface -> stack W<TAG> -> readers
set -e
cd /workdir/pommeret/ink0306/prix_out/fable0358_gauche; S=/people/pommeret/vesuvius/agents/fable0358_gauche/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python
T=$1; ROT=$2; MODELS=${3:-rv3}; NAME=${4:-W$T}
$PY $S/tifxyz2chart.py surfaces/c2${T}_flat.tifxyz keep/${NAME}_chart.npz --rot $ROT
$PY $S/render_par.py keep/${NAME}_chart.npz keep/${NAME}_thick.npy --half 20 --proc 8 | tail -1
$S/chain_read2.sh ${NAME} $MODELS

