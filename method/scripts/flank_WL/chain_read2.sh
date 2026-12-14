#!/bin/bash
set -e
cd /workdir/pommeret/ink0306/prix_out/fable0358_avantbeta; S=/people/pommeret/vesuvius/agents/fable0358_avantbeta/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python
NAME=$1; MODELS=${2:-rv3}
$PY $S/snap_flat.py keep/${NAME}_thick.npy keep/${NAME}_chart.npz keep/${NAME}
$S/gpu_infer.sh keep/${NAME}_stack.npy maps ${NAME} --centre 12 --models $MODELS --faces reverse,forward
echo CHAIN_READ_DONE $NAME
