#!/bin/bash
# chain_union.sh NAME FLANK_STATE.npz : patches -> joint parametrisation -> source mesh -> flatboi/SLIM -> chart in the W5 orientation -> slab -> snap
set -e
cd /workdir/pommeret/ink0306/prix_out/fable0358_flanc; S=/people/pommeret/vesuvius/agents/fable0358_flanc/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; T=/dev/shm/pommeret_fable0358_flanc
N=$1; ST=$2; REF=/workdir/pommeret/ink0306/prix_out/fable0358_contact/keep/W5_geom.npz
$PY $S/patches.py $ST $T/patches_$N.npz | tail -5
$PY $S/union.py $T/patches_$N.npz keep/${N}_U_geom.npz | tail -9
HW=$($PY -c "import numpy as np; v=np.load('keep/${N}_U_geom.npz')['valid']; print('0,%d,0,%d'%v.shape)")
$PY $S/make_source_mesh.py keep/${N}_U_geom.npz surfaces/${N}_source.tifxyz $HW 12
rm -rf surfaces/${N}_flat.tifxyz surfaces/${N}_flat.tifxyz_*; PASTIX_NUM_THREADS=3 timeout 2400 vcbin/flatboi surfaces/${N}_source.tifxyz --output=surfaces/${N}_flat.tifxyz --keep=20 50 --tol=0.0001 > logs/flatboi_$N.log 2>&1 || { echo FLATBOI_FAILED; exit 1; }
tr '\n' ' ' < surfaces/${N}_flat.tifxyz_energies_flatboi.txt; echo
$PY $S/tifxyz2chart.py surfaces/${N}_flat.tifxyz $T/${N}_chart0.npz --ref $REF | tail -4
ROT=$($PY $S/alignrot.py $T/${N}_chart0.npz $REF | tee /dev/stderr | grep ^ROT | cut -d' ' -f2)
$PY $S/tifxyz2chart.py surfaces/${N}_flat.tifxyz keep/${N}_chart.npz --ref $REF --rot $ROT | tail -4
$PY $S/alignrot.py keep/${N}_chart.npz $REF keep/${N}_to_W5.npz
rm -f $T/${N}_chart0.npz
$PY $S/render_par.py keep/${N}_chart.npz keep/${N}_thick.npy --half 24 --proc 8 | tail -1
$PY $S/snap_flat.py keep/${N}_thick.npy keep/${N}_chart.npz keep/${N}
echo CHAIN_UNION_DONE $N
