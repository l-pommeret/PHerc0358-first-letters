#!/bin/bash
# w5_chain.sh : final surface W5 = W2 + lamella-following extension (holes, margins, below row 4) -> slab, re-snap, Reader V3 passes, controls
set -e
cd /workdir/pommeret/ink0306/prix_out/fable0358_contact
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/people/pommeret/vesuvius/agents/fable0358_contact/scripts
$PY - <<'P'
import numpy as np
g = np.load('keep/E7_geom.npz'); np.savez_compressed('keep/W5_chart.npz', P=g['Q'], N=g['N'], valid=g['valid'])
print('W5 chart valid mm2', g['valid'].sum() * 9.362e-3 ** 2, 'new mm2', g['new'].sum() * 9.362e-3 ** 2)
P
$PY $S/render_par.py keep/W5_chart.npz keep/W5_thick24.npy --half 24 --proc 8 > logs/render_W5.log 2>&1
$PY $S/peel_stack.py keep/W5_thick24.npy keep/W5_chart.npz keep/W5 --nopeel > logs/peel_W5.log 2>&1
$S/gpu_infer.sh keep/W5_stack.npy maps W5 --centre 12 --models rv3 --faces reverse,forward --offsets 0 > logs/infer_W5.log 2>&1
$S/gpu_infer.sh keep/W5_stack.npy maps W5 --centre 12 --models rv3 --faces reverse --offsets=-2,2 >> logs/infer_W5.log 2>&1
$S/gpu_infer.sh keep/W5_stack.npy maps W5 --centre 12 --models rv3 --faces reverse --rot90 >> logs/infer_W5.log 2>&1
$S/gpu_infer.sh keep/W5_stack.npy maps W5 --centre 12 --models rv3 --faces reverse --shuffle >> logs/infer_W5.log 2>&1
$S/gpu_infer.sh keep/W5_stack.npy maps W5 --centre 12 --models tube,u3d,trace --faces reverse >> logs/infer_W5.log 2>&1
$PY $S/consensus.py W5 >> logs/infer_W5.log 2>&1
echo W5_CHAIN_DONE
