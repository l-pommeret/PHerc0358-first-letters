#!/bin/bash
# run_stage1_c.sh "<all block ids>" "<new ids, comma-separated>" : X5c, stage 1 (correction field, three-settings table, re-flattening, mesh merged into X5b), then the chain run_all_c.sh
S=/people/pommeret/vesuvius/agents/fable0358_x5b/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; cd /dev/shm/pommeret_fable0358_x5b/x5c
$PY $S/d0_correction.py $1 > logs/d0.log 2>&1 || exit 1
$PY - <<'P'
import numpy as np
C = np.load('keep/COR.npz'); np.savez_compressed('keep/COR_hs.npz', hs=C['hs'], w=C['w'], blab=C['blab'], bay=C['bay'])
P
$PY $S/c10_settings.py > logs/settings.log 2>&1
$PY $S/d1_reflat.py 150 > logs/d1.log 2>&1 || exit 1
$PY $S/m0_mesh_c.py surfaces/PHerc0358_siteB_X5c.tifxyz PHerc0358_siteB_X5c $2 > logs/m0.log 2>&1 || exit 1
echo STAGE1_DONE >> logs/m0.log
$S/run_all_c.sh > logs/run_all.log 2>&1
