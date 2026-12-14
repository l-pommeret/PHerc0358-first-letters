#!/bin/bash
# x_chain_final.sh SNAPTAG MESHNAME TAG [export flags] : final mesh from the snapped geometry keep/SNAPTAG_geom.npz -> chart from the mesh alone
# -> 25-plane CT stack rendered from the mesh -> frozen readers and procedure controls -> consensus (maps/TAG_*)
set -e
cd /workdir/pommeret/ink0306/prix_out/fable0358_flanc
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/people/pommeret/vesuvius/agents/fable0358_flanc/scripts; SN=$1; NAME=$2; T=$3; shift 3
$PY $S/x_export_mesh.py keep/${SN}_geom.npz surfaces/$NAME.tifxyz $NAME 4 "$@" > logs/export_$T.log 2>&1
$PY $S/s7_mesh2chart.py surfaces/$NAME.tifxyz keep/${T}_meshchart.npz keep/${SN}_geom.npz > logs/mesh2chart_$T.log 2>&1
$PY $S/render_par.py keep/${T}_meshchart.npz keep/${T}_stack.npy --half 12 --proc 8 > logs/render_$T.log 2>&1
$PY - $T <<'P'
import sys, numpy as np
T = sys.argv[1]; st = np.load('keep/%s_stack.npy' % T, mmap_mode='r+'); v = np.load('keep/%s_meshchart.npz' % T)['valid']
for i in range(st.shape[0]):
    a = np.array(st[i]); a[~v] = 0; a[(a == 0) & v] = 1; st[i] = a
st.flush(); print('stack fixed', st.shape, 'valid', int(v.sum()))
P
echo STACK_DONE $T
G="$S/gpu_infer.sh keep/${T}_stack.npy maps $T --centre 12"
$G --models rv3 --faces reverse,forward --offsets 0 > logs/infer_$T.log 2>&1
$G --models rv3 --faces reverse --offsets=-2,2 >> logs/infer_$T.log 2>&1
$G --models rv3 --faces reverse --rot90 >> logs/infer_$T.log 2>&1
$G --models rv3 --faces reverse --shuffle >> logs/infer_$T.log 2>&1
$PY $S/consensus.py $T >> logs/infer_$T.log 2>&1
echo RV3_DONE $T
$G --models rv3 --faces forward --offsets=-2,2 >> logs/infer_$T.log 2>&1
$G --models rv3 --faces forward --rot90 >> logs/infer_$T.log 2>&1
$G --models tube,u3d,trace --faces reverse,forward >> logs/infer_$T.log 2>&1
$G --models rv3 --faces reverse --offsets=-4,4 >> logs/infer_$T.log 2>&1
$PY $S/consensus.py $T >> logs/infer_$T.log 2>&1
echo FINAL_CHAIN_DONE $T
