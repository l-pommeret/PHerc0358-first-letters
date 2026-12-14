#!/bin/bash
set -e
P=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts; M=/workdir/pommeret/ink0306/prix_out/fable0358_3/maps; T=/dev/shm/pommeret_fable0358_3
cd $T
$P $S/assemble_wall3.py TA_traces.npz $T/WY -250,1750 700 0.7 50 | tail -6
$P $S/render_field.py WY_chart.npz $T/WY_thick.npy --half 56 | tail -1
$P $S/crossings.py WY_thick.npy WY_layers.npz | tail -1
$P $S/peel.py WY_layers.npz WY_peel.npz --seed 502,1750,56 --minpx 2500 --maxsurf 300 | tail -2
IDS=$($P $S/wall_pick2.py WY_peel.npz WY_chart.npz 56); echo "picked $IDS"
$P $S/surfstack.py WY_thick.npy WY_layers.npz WY_peel.npz $IDS $T/WYS --margin 30 | tail -2
CUDA_VISIBLE_DEVICES=1 $P $S/infer_stack.py WYS_stack.npy $M WY --centre 12 --models rv3 --faces reverse,forward --offsets 0 | grep MAP_DONE
echo WY_DONE
