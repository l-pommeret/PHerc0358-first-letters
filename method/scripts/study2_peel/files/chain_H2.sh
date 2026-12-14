#!/bin/bash
cd /workdir/pommeret/ink0306/prix_out/fable0358_2
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; SD=/people/pommeret/vesuvius/agents/fable0358_2/scripts; T=/dev/shm/pommeret_fable0358_2
export PYTHONDONTWRITEBYTECODE=1
until grep -q CHAIN_DONE logs/chain_H.log; do sleep 10; done
for spec in "HU1b:7" "HD1b:8" "HU2b:14+20" "HD2b:18+35"; do
  name=${spec%%:*}; ids=${spec##*:}
  nice -n 5 $PY -B $SD/surfstack.py $T/H_thick.npy $T/H_layers.npz $T/H_peel.npz $ids $T/$name || continue
  CUDA_VISIBLE_DEVICES=1 nice -n 5 $PY -B $SD/infer_stack.py $T/${name}_stack.npy maps $name --centre 12 --models rv3 --faces reverse,forward --offsets=0
  rm -f $T/${name}_stack.npy
done
echo CHAIN_DONE
