#!/bin/bash
cd /workdir/pommeret/ink0306/prix_out/fable0358_2
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; SD=/people/pommeret/vesuvius/agents/fable0358_2/scripts; T=/dev/shm/pommeret_fable0358_2
export PYTHONDONTWRITEBYTECODE=1
nice -n 5 $PY -B $SD/render_thick.py surfaces/L1win_flat.tifxyz $T/H_thick.npy --half 48 || exit 1
nice -n 5 $PY -B $SD/crossings.py $T/H_thick.npy $T/H_layers.npz || exit 1
SP=$($PY -B -c "import numpy as np; g=np.load('$T/H_thick_geom.npz'); print('%d,%d,48' % tuple(g['seed_pixel']))")
nice -n 5 $PY -B $SD/peel.py $T/H_layers.npz $T/H_peel.npz --seed $SP --minpx 6000 --grid 60 --maxsurf 400 || exit 1
$PY -B $T/levels.py > logs/levels_H.txt 2>&1; cat logs/levels_H.txt
for name in HU1 HD1 HU2 HD2; do
  ids=$(grep "^$name " logs/levels_H.txt | sed 's/.*IDS \([0-9+]*\) .*/\1/')
  [ -z "$ids" ] && continue
  nice -n 5 $PY -B $SD/surfstack.py $T/H_thick.npy $T/H_layers.npz $T/H_peel.npz $ids $T/$name || continue
  CUDA_VISIBLE_DEVICES=1 nice -n 5 $PY -B $SD/infer_stack.py $T/${name}_stack.npy maps $name --centre 12 --models rv3 --faces reverse,forward --offsets=0
done
echo CHAIN_DONE
