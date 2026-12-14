#!/bin/bash
# run_final_pack.sh : neutral review set (X5b + X5c + controls), then the light copies to /workdir (x0_pack2.py for what the resumption added, x0_pack_c.py for X5c).  Can be run again when more maps exist.
S=/people/pommeret/vesuvius/agents/fable0358_x5b/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; B=/dev/shm/pommeret_fable0358_x5b; cd $B
$PY $S/n1_spec.py > logs/neutral.log 2>&1 && $PY $S/n2_spec_c.py >> logs/neutral.log 2>&1 || { echo SPEC_FAIL; exit 1; }
find neutral -name 'q*.png' -delete
NEUTRAL_Q64=1 $PY $S/neutral.py private/neutral_spec_PRIVATE.json >> logs/neutral.log 2>&1 || { echo NEUTRAL_FAIL; exit 1; }
$PY $S/x0_pack2.py > logs/pack2.log 2>&1 || echo PACK2_FAIL
cd $B/x5c && $PY $S/x0_pack_c.py > logs/pack_c.log 2>&1 || echo PACKC_FAIL
echo FINAL_PACK_DONE
