#!/bin/bash
cd /workdir/pommeret/ink0306/prix_out/fable0358_2
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; SD=/people/pommeret/vesuvius/agents/fable0358_2/scripts; T=/dev/shm/pommeret_fable0358_2
export PYTHONDONTWRITEBYTECODE=1
$PY -B $SD/make_source_mesh.py $T/X2R_geom.npz surfaces/X2win_source.tifxyz 0,3216,0,3775 12 || exit 1
PASTIX_NUM_THREADS=3 timeout 900 vcbin/flatboi surfaces/X2win_source.tifxyz --output=surfaces/X2win_flat.tifxyz --keep=20 50 --tol=0.0001 > logs/flatboi_X2.log 2>&1 || exit 1
nice -n 5 $PY -B $SD/render_thick.py surfaces/X2win_flat.tifxyz $T/G_thick.npy --half 20 || exit 1
OMP_NUM_THREADS=4 nice -n 5 $PY -B $SD/snap_flat.py $T/G_thick.npy $T/G_thick_geom.npz $T/G1 || exit 1
$PY -B $SD/fibangle.py $T/G1_stack.npy
CUDA_VISIBLE_DEVICES=1 nice -n 5 $PY -B $SD/infer_stack.py $T/G1_stack.npy maps G1 --centre 12 --models rv3 --faces reverse,forward --offsets=0
CUDA_VISIBLE_DEVICES=1 nice -n 5 $PY -B $SD/infer_stack.py $T/G1_stack.npy maps G1 --centre 12 --models tube --faces reverse --offsets=0
echo CHAIN_DONE
