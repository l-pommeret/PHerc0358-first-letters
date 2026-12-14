#!/bin/bash
# pass2_chain.sh W : second-pass result of window W -> state W2 -> levels -> reading chain
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; D=/workdir/pommeret/ink0306/prix_out/fable0358_deroule/surfaces/states; cd /dev/shm/pommeret_fable0358_geom; W=$1
until grep -q "STAGEB_DONE\|Traceback" logs/B_$W.log 2>/dev/null; do sleep 10; done
$PY scripts/A2state.py ${W}2 $D/${W}x_explo.npz && $PY scripts/verify2.py ${W}2 && scripts/chain.sh ${W}2 full
echo PASS2_CHAIN_DONE $W
