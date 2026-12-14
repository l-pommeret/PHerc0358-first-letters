#!/bin/bash
cd /workdir/pommeret/ink0306/prix_out/fable0358_gauche; S=/people/pommeret/vesuvius/agents/fable0358_gauche/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python
$PY $S/render_par.py keep/Wm_chart.npz keep/Wm_thick.npy --half 20 --proc 8 | tail -1
$S/chain_read2.sh Wm rv3
echo CHAIN_WM_DONE
