#!/bin/bash
cd /workdir/pommeret/ink0306/prix_out/fable0358_flanc2; S=/people/pommeret/vesuvius/agents/fable0358_flanc2/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; F=/workdir/pommeret/ink0306/prix_out/fable0358_flanc; T=/dev/shm/pommeret_fable0358_flanc2
B="keep/X1c_geom.npz $F/keep/X1_labels.npz keep/X1_fibP.npz"; C="--iters 120 --exclude keep/X1_patches_excluded.npy --wblock 0.15"; R="--region 0,99999,0,2700 --pinx 2700 --fixw5 1"
run() { n=$1; shift; echo "== $n"; $PY $S/f2_fibflat.py $B $T/q_$n.npz $C "$@" | grep -E "final, stage-1"; }
run lam0 --lam 0 --sig 2 --cut wide $R
run lam10 --lam 10 --sig 2 --cut wide $R
run lam100 --lam 100 --sig 2 --cut wide $R
run sig1 --lam 30 --sig 1 --cut wide $R
run sig4 --lam 30 --sig 4 --cut wide $R
run cutarcs --lam 30 --sig 2 --cut arcs $R
run everywhere --lam 30 --sig 2 --cut wide --fixw5 0
$PY $S/a3_sens.py keep/ff_F.npz $T/p_pin3100.npz $T/q_lam0.npz $T/q_lam10.npz $T/q_lam100.npz $T/q_sig1.npz $T/q_sig4.npz $T/q_cutarcs.npz $T/q_everywhere.npz > logs/sens_table2.log 2>&1
echo SENS2_DONE
