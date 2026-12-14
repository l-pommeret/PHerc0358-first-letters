#!/bin/bash
# relimb_iter3.sh IN_STATE OUT_STATE TAG [half] [reach] [tol] [seam: 0|1] [depth] : one incremental re-charting iteration (old pixels fixed); CT on demand
set -e
cd /workdir/pommeret/ink0306/prix_out/fable0358_flanc; S=/people/pommeret/vesuvius/agents/fable0358_flanc/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python
FR=/workdir/pommeret/ink0306/prix_out/fable0358_avantbeta/keep/FV_frame.npz; T0=/dev/shm/pommeret_fable0358_flanc
IN=$1; OUT=$2; T=$3; HALF=${4:-36}; REACH=${5:-260}; TOL=${6:-1.5}; SEAM=${7:-0}; DEPTH=${8:-6}
$PY $S/relimb2.py slab $FR $IN $T0/RL_$T.npy $HALF $REACH | tail -1
$PY $S/crossings_seam.py $T0/RL_$T.npy $T0/RL_${T}_layers.npz --depth $DEPTH | tail -1
$PY $S/relimb2.py initmap $IN $T0/RL_$T.npy $T0/RL_${T}_init.npy
if [ "$SEAM" = "1" ]; then SF=--seam; else SF=; fi
$PY $S/peel_fix.py $T0/RL_${T}_layers.npz $T0/RL_${T}_init.npy $T0/RL_${T}_pf.npz --tol $TOL $SF | tail -2
$PY $S/relimb2.py merge2 $IN $T0/RL_$T.npy $T0/RL_${T}_pf.npz $OUT
rm -f $T0/RL_${T}_init.npy $T0/RL_$T.npy $T0/RL_${T}_layers.npz $T0/RL_${T}_aext.npy $T0/RL_${T}_pf.npz
echo ITER_DONE $T
