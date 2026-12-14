#!/bin/bash
cd /workdir/pommeret/ink0306/prix_out/fable0358_avantbeta; S=/people/pommeret/vesuvius/agents/fable0358_avantbeta/scripts
N=${1:-Wv2}
$S/gpu_infer.sh keep/${N}_stack.npy maps $N --centre 12 --models tube,u3d,trace --faces reverse,forward
$S/gpu_infer.sh keep/${N}_stack.npy maps $N --centre 12 --models rv3 --faces reverse --shuffle
$S/gpu_infer.sh keep/${N}_stack.npy maps $N --centre 12 --models rv3 --faces reverse --offsets=-4,-2,2,4
$S/gpu_infer.sh keep/${N}_stack.npy maps $N --centre 12 --models rv3 --faces reverse --rot90
echo Q_DONE $N
