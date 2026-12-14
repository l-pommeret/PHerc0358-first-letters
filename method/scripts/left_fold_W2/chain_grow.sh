#!/bin/bash
# chain_grow.sh GROW.npz BASE NAME : merged mesh -> flatboi -> row angle -> rotated chart -> slab -> snap -> Reader V3
cd /workdir/pommeret/ink0306/prix_out/fable0358_gauche; S=/people/pommeret/vesuvius/agents/fable0358_gauche/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python
GROW=$1; BASE=$2; NAME=$3
$PY $S/grow2mesh.py $GROW keep/${BASE}_geom.npz surfaces/${NAME}_source.tifxyz 2 || exit 1
rm -rf surfaces/${NAME}_flat.tifxyz surfaces/${NAME}_flat.tifxyz_*; PASTIX_NUM_THREADS=3 timeout 1500 vcbin/flatboi surfaces/${NAME}_source.tifxyz --output=surfaces/${NAME}_flat.tifxyz --keep=20 50 --tol=0.0001 > logs/flatboi_$NAME.log 2>&1 || exit 1
tr '\n' ' ' < surfaces/${NAME}_flat.tifxyz_energies_flatboi.txt; echo
$PY $S/tifxyz2chart.py surfaces/${NAME}_flat.tifxyz keep/${NAME}_chart0.npz || exit 1
ANG=$($PY $S/rowangle.py keep/${NAME}_chart0.npz $BASE | grep ANGLE | cut -d' ' -f2); echo row angle $ANG
$PY $S/tifxyz2chart.py surfaces/${NAME}_flat.tifxyz keep/${NAME}_chart.npz --rot $ANG || exit 1
rm -f keep/${NAME}_chart0.npz
$PY $S/render_par.py keep/${NAME}_chart.npz keep/${NAME}_thick.npy --half 20 --proc 8 | tail -1
$S/chain_read2.sh ${NAME} rv3
echo CHAIN_GROW_DONE $NAME
