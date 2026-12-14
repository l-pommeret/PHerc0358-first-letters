#!/bin/bash
# chain_all.sh TAG SEED ROT : wait for the slab render, then peel -> mesh -> flatboi -> flat chart -> render -> snap -> Reader V3
cd /workdir/pommeret/ink0306/prix_out/fable0358_gauche; S=/people/pommeret/vesuvius/agents/fable0358_gauche/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python
T=$1; SEED=$2; ROT=$3
until grep -q RENDER_DONE logs/render_c2$T.log; do sleep 3; done
$S/chain_peel.sh $T $SEED 56 || exit 1
read H W < <($PY -c "import numpy as np; g=np.load('keep/c2${T}_Q_geom.npz'); print(*g['valid'].shape)")
$PY $S/make_source_mesh.py keep/c2${T}_Q_geom.npz surfaces/c2${T}_source.tifxyz 0,$H,0,$W 12 || exit 1
rm -rf surfaces/c2${T}_flat.tifxyz surfaces/c2${T}_flat.tifxyz_*; PASTIX_NUM_THREADS=3 timeout 1500 vcbin/flatboi surfaces/c2${T}_source.tifxyz --output=surfaces/c2${T}_flat.tifxyz --keep=20 50 --tol=0.0001 > logs/flatboi_c2$T.log 2>&1 || exit 1
tr '\n' ' ' < surfaces/c2${T}_flat.tifxyz_energies_flatboi.txt; echo
$PY $S/tifxyz2chart.py surfaces/c2${T}_flat.tifxyz keep/W${T}_chart0.npz || exit 1
ANG=$($PY $S/rowangle.py keep/W${T}_chart0.npz Wv2 | grep ANGLE | cut -d' ' -f2); echo row angle $ANG; rm -f keep/W${T}_chart0.npz
$S/chain_read.sh $T $ANG rv3
echo CHAIN_ALL_DONE $T
