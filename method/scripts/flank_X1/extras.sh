#!/bin/bash
# extras.sh NAME : (1) depth sweep of Reader V3 on the un-snapped slab (centre 24, offsets -12..+12) ; (2) tangent-plane charts (no flattening) around given chart pixels
# usage: extras.sh NAME "tag:yc,xc tag:yc,xc ..."
cd /workdir/pommeret/ink0306/prix_out/fable0358_flanc; S=/people/pommeret/vesuvius/agents/fable0358_flanc/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; N=$1
$S/gpu_infer.sh keep/${N}_thick.npy maps ${N}s --centre 24 --models rv3 --faces reverse --offsets=-12,-8,-4,0,4,8,12
for item in $2; do
  tag=${item%%:*}; pos=${item##*:}
  $PY $S/tangent_chart.py keep/${N}_geom.npz keep/T${tag}_chart.npz $pos 300
  $PY $S/render_par.py keep/T${tag}_chart.npz keep/T${tag}_thick.npy --half 24 --proc 4 | tail -1
  $PY $S/snap_flat.py keep/T${tag}_thick.npy keep/T${tag}_chart.npz keep/T${tag} | tail -1
  $S/gpu_infer.sh keep/T${tag}_stack.npy maps T${tag} --centre 12 --models rv3,tube --faces reverse,forward
done
echo EXTRAS_DONE $N
