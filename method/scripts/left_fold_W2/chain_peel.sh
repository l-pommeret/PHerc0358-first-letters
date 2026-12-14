#!/bin/bash
# chain_peel.sh TAG SEED(y,x,k) HALF : crossings -> peel (seeded surface only) -> surfstack -> geometry for chart keep/chart2_TAG.npz, slab keep/c2TAG_thick.npy
set -e
cd /workdir/pommeret/ink0306/prix_out/fable0358_gauche; S=/people/pommeret/vesuvius/agents/fable0358_gauche/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python
T=$1; SEED=$2; HALF=${3:-56}
$PY $S/crossings.py keep/c2${T}_thick.npy keep/c2${T}_layers.npz | tail -1
$PY $S/peel.py keep/c2${T}_layers.npz keep/c2${T}_peel.npz --seed $SEED --maxsurf 1 --grid 100000 | tail -2
$PY $S/surfstack.py keep/c2${T}_thick.npy keep/c2${T}_layers.npz keep/c2${T}_peel.npz 1 keep/c2${T}_S --half 12 --margin 64
$PY $S/mkgeom.py keep/chart2_${T}.npz keep/c2${T}_S_geom.npz keep/c2${T}_Q_geom.npz $HALF
echo CHAIN_PEEL_DONE $T
