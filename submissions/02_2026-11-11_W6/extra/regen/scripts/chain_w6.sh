#!/bin/bash
# chain_w6.sh : final mesh (with seam repair) -> chart from the mesh alone -> 25-plane CT stack -> frozen readers and controls
set -e
cd /workdir/pommeret/ink0306/prix_out/fable0358_finale
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/people/pommeret/vesuvius/agents/fable0358_finale/scripts; NAME=PHerc0358_siteB_W6
# (mesh already exported: s6_export_mesh.py keep/W6s_geom.npz surfaces/$NAME.tifxyz $NAME 4 --repair)
$PY $S/s7_mesh2chart.py surfaces/$NAME.tifxyz keep/W6_meshchart.npz keep/W6s_geom.npz > logs/mesh2chart_W6.log 2>&1
$PY $S/render_par.py keep/W6_meshchart.npz keep/W6_stack.npy --half 12 --proc 8 > logs/render_W6_final.log 2>&1
$PY - <<'P'
import numpy as np
st = np.load('keep/W6_stack.npy', mmap_mode='r+'); v = np.load('keep/W6_meshchart.npz')['valid']
for i in range(st.shape[0]):
    a = np.array(st[i]); a[~v] = 0; a[(a == 0) & v] = 1; st[i] = a
st.flush(); print('stack fixed', st.shape, 'valid', int(v.sum()))
P
echo STACK_DONE
$S/gpu_infer.sh keep/W6_stack.npy maps W6 --centre 12 --models rv3 --faces reverse,forward --offsets 0 > logs/infer_W6.log 2>&1
$S/gpu_infer.sh keep/W6_stack.npy maps W6 --centre 12 --models rv3 --faces reverse --offsets=-2,2 >> logs/infer_W6.log 2>&1
$S/gpu_infer.sh keep/W6_stack.npy maps W6 --centre 12 --models rv3 --faces reverse --rot90 >> logs/infer_W6.log 2>&1
$S/gpu_infer.sh keep/W6_stack.npy maps W6 --centre 12 --models rv3 --faces reverse --shuffle >> logs/infer_W6.log 2>&1
$S/gpu_infer.sh keep/W6_stack.npy maps W6 --centre 12 --models rv3 --faces forward --offsets=-2,2 >> logs/infer_W6.log 2>&1
$S/gpu_infer.sh keep/W6_stack.npy maps W6 --centre 12 --models rv3 --faces forward --rot90 >> logs/infer_W6.log 2>&1
$PY $S/consensus.py W6 >> logs/infer_W6.log 2>&1
echo RV3_DONE
$S/gpu_infer.sh keep/W6_stack.npy maps W6 --centre 12 --models tube,u3d,trace --faces reverse,forward >> logs/infer_W6.log 2>&1
$PY $S/consensus.py W6 >> logs/infer_W6.log 2>&1
echo W6_CHAIN_DONE
