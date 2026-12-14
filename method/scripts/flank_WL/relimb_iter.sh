#!/bin/bash
# relimb_iter.sh IN_STATE OUT_STATE TAG [half] [reach] [tol] [seam_depth] : one re-charting iteration of the limb face
set -e
cd /workdir/pommeret/ink0306/prix_out/fable0358_avantbeta; S=/people/pommeret/vesuvius/agents/fable0358_avantbeta/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python
IN=$1; OUT=$2; T=$3; HALF=${4:-36}; REACH=${5:-260}; TOL=${6:-1.5}; DEPTH=${7:-6}
$PY $S/relimb.py slab view/secB_frame.npz $IN keep/RL_$T.npy $HALF $REACH | tail -1
$PY $S/crossings_seam.py keep/RL_$T.npy keep/RL_${T}_layers.npz --depth $DEPTH | tail -1
$PY $S/peel.py keep/RL_${T}_layers.npz keep/RL_${T}_peel.npz --seed ${SEED:-200,450,$HALF} --tol $TOL --maxsurf 1 --grid 100000 | tail -2
$PY $S/relimb.py merge $IN keep/RL_$T.npy keep/RL_${T}_layers.npz keep/RL_${T}_peel.npz $OUT
echo ITER_DONE $T
