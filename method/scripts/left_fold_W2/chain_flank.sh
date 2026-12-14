#!/bin/bash
# chain_flank.sh TAG SEED : flank chart keep/chart2_TAG.npz -> slab +-40 -> peel -> mesh -> flatboi
cd /workdir/pommeret/ink0306/prix_out/fable0358_gauche; S=/people/pommeret/vesuvius/agents/fable0358_gauche/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python
T=$1; SEED=$2
$PY $S/render_par.py keep/chart2_$T.npz keep/c2${T}_thick.npy --half 40 --proc 8 | tail -1
$S/chain_peel.sh $T $SEED 40 || exit 1
read H W < <($PY -c "import numpy as np; g=np.load('keep/c2${T}_Q_geom.npz'); print(*g['valid'].shape)")
$PY $S/make_source_mesh.py keep/c2${T}_Q_geom.npz surfaces/c2${T}_source.tifxyz 0,$H,0,$W 12 || exit 1
rm -rf surfaces/c2${T}_flat.tifxyz surfaces/c2${T}_flat.tifxyz_*; PASTIX_NUM_THREADS=3 timeout 1500 vcbin/flatboi surfaces/c2${T}_source.tifxyz --output=surfaces/c2${T}_flat.tifxyz --keep=20 50 --tol=0.0001 > logs/flatboi_c2$T.log 2>&1 || exit 1
tr '\n' ' ' < surfaces/c2${T}_flat.tifxyz_energies_flatboi.txt; echo
$PY $S/tifxyz2chart.py surfaces/c2${T}_flat.tifxyz keep/${T}flat_chart.npz --ref keep/Wv2_geom.npz
echo CHAIN_FLANK_DONE $T
