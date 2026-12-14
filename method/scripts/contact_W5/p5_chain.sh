#!/bin/bash
# p5_chain.sh : smooth digital peel on the W5 slab (two variants), Reader V3 in both orders
cd /workdir/pommeret/ink0306/prix_out/fable0358_contact
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/people/pommeret/vesuvius/agents/fable0358_contact/scripts
until grep -q RENDER_DONE logs/render_W5.log 2>/dev/null; do sleep 5; done
$PY $S/peel_stack.py keep/W5_thick24.npy keep/W5_chart.npz keep/P5 --smooth --contact cut > logs/peel_P5.log 2>&1 &
$PY $S/peel_stack.py keep/W5_thick24.npy keep/W5_chart.npz keep/P5k --smooth > logs/peel_P5k.log 2>&1 &
wait
$S/gpu_infer.sh keep/P5_stack.npy maps P5 --centre 12 --models rv3 --faces reverse,forward > logs/infer_P5.log 2>&1
$S/gpu_infer.sh keep/P5k_stack.npy maps P5k --centre 12 --models rv3 --faces reverse,forward >> logs/infer_P5.log 2>&1
$S/gpu_infer.sh keep/P5_stack.npy maps P5 --centre 12 --models rv3 --faces reverse --offsets=-2,2 >> logs/infer_P5.log 2>&1
$S/gpu_infer.sh keep/P5_stack.npy maps P5 --centre 12 --models rv3 --faces reverse --rot90 >> logs/infer_P5.log 2>&1
$S/gpu_infer.sh keep/P5_stack.npy maps P5 --centre 12 --models rv3 --faces reverse --shuffle >> logs/infer_P5.log 2>&1
$PY $S/consensus.py P5 >> logs/infer_P5.log 2>&1
echo P5_CHAIN_DONE
