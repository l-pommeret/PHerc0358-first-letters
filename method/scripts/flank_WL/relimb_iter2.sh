#!/bin/bash
# relimb_iter2.sh IN_STATE OUT_STATE TAG [half] [reach] [tol] [seam: 0|1] [depth] : one incremental re-charting iteration (old pixels fixed)
set -e
cd /workdir/pommeret/ink0306/prix_out/fable0358_avantbeta; S=/people/pommeret/vesuvius/agents/fable0358_avantbeta/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python
IN=$1; OUT=$2; T=$3; HALF=${4:-36}; REACH=${5:-260}; TOL=${6:-1.5}; SEAM=${7:-1}; DEPTH=${8:-6}
$PY $S/relimb.py slab view/secB_frame.npz $IN keep/RL_$T.npy $HALF $REACH | tail -1
$PY $S/crossings_seam.py keep/RL_$T.npy keep/RL_${T}_layers.npz --depth $DEPTH | tail -1
$PY $S/relimb.py initmap $IN keep/RL_$T.npy keep/RL_${T}_init.npy
if [ "$SEAM" = "1" ]; then SF=--seam; else SF=; fi
$PY $S/peel_fix.py keep/RL_${T}_layers.npz keep/RL_${T}_init.npy keep/RL_${T}_pf.npz --tol $TOL $SF | tail -2
$PY $S/relimb.py merge2 $IN keep/RL_$T.npy keep/RL_${T}_pf.npz $OUT
rm -f keep/RL_${T}_init.npy
echo ITER_DONE $T
