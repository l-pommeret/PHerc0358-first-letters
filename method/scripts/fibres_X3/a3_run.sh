#!/bin/bash
cd /workdir/pommeret/ink0306/prix_out/fable0358_flanc2; S=/people/pommeret/vesuvius/agents/fable0358_flanc2/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; F=/workdir/pommeret/ink0306/prix_out/fable0358_flanc; T=/dev/shm/pommeret_fable0358_flanc2
B="$F/keep/X1_geom.npz $F/keep/X1_labels.npz keep/X1_fibH2.npz"; R="--region 0,99999,0,2700 --fixw5 1 --exclude keep/X1_patches_excluded.npy"
$PY $S/f2_fibflat.py $B $T/s_lam10.npz --lam 10 --cut wide $R | grep -E "final, stage-1"
$PY $S/f2_fibflat.py $B $T/s_lam100.npz --lam 100 --cut wide $R | grep -E "final, stage-1"
$PY $S/f2_fibflat.py $B $T/s_lam0.npz --lam 0 --cut wide $R | grep -E "final, stage-1"
$PY $S/f2_fibflat.py $B $T/s_sig1.npz --lam 30 --sig 1 --cut wide $R | grep -E "final, stage-1"
$PY $S/f2_fibflat.py $B $T/s_sig4.npz --lam 30 --sig 4 --cut wide $R | grep -E "final, stage-1"
$PY $S/f2_fibflat.py $B $T/s_cutarcs.npz --lam 30 --cut arcs $R | grep -E "final, stage-1"
$PY $S/f2_fibflat.py $B $T/s_nocut.npz --lam 30 --cut none $R | grep -E "final, stage-1"
$PY $S/f2_fibflat.py $B $T/s_everywhere.npz --lam 30 --cut wide --fixw5 0 --exclude keep/X1_patches_excluded.npy | grep -E "final, stage-1"
$PY $S/f2_fibflat.py $F/keep/X1_geom.npz $F/keep/X1_labels.npz keep/X1_fibH.npz $T/s_noexcl.npz --lam 30 --cut wide --region 0,99999,0,2700 --fixw5 1 | grep -E "final, stage-1"
$PY $S/a3_sens.py keep/ff_D.npz $T/s_lam0.npz $T/s_lam10.npz $T/s_lam100.npz $T/s_sig1.npz $T/s_sig4.npz $T/s_cutarcs.npz $T/s_nocut.npz $T/s_everywhere.npz $T/s_noexcl.npz
echo SENS_DONE
