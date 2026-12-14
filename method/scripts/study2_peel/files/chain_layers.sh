#!/bin/bash
cd /workdir/pommeret/ink0306/prix_out/fable0358_2
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; SD=/people/pommeret/vesuvius/agents/fable0358_2/scripts; T=/dev/shm/pommeret_fable0358_2
export PYTHONDONTWRITEBYTECODE=1
for spec in "U1:21+76+54+93+58+19+25" "D1:14+90+27+84+73" "U2:18+78+20" "D2:13+39+72+38"; do
  name=${spec%%:*}; ids=${spec##*:}
  nice -n 5 $PY -B $SD/surfstack.py $T/Bp_thick.npy $T/Bp_layers.npz $T/Bp_peel.npz $ids $T/$name || continue
  CUDA_VISIBLE_DEVICES=1 nice -n 5 $PY -B $SD/infer_stack.py $T/${name}_stack.npy maps $name --centre 12 --models rv3 --faces reverse,forward --offsets=0
done
echo CHAIN_DONE
