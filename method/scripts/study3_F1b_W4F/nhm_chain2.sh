#!/bin/bash
set -e
P=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts; M=/workdir/pommeret/ink0306/prix_out/fable0358_3/maps; T=/dev/shm/pommeret_fable0358_3
cd $T
SEED=$($P -c "import numpy as np; g=np.load('$T/NH_thick_geom.npz'); y,x=g['seed_pixel']; print(f'{y},{x},40')")
$P $S/peel.py NH_layers.npz NH_peel.npz --seed $SEED --minpx 3000 --maxsurf 40 > $T/NH_peel.log 2>&1; grep "surface 1 " $T/NH_peel.log
$P $S/surfstack.py NH_thick.npy NH_layers.npz NH_peel.npz 1 $T/NHS --margin 40 | tail -2
CUDA_VISIBLE_DEVICES=1 $P $S/infer_stack.py NHS_stack.npy $M NHS --centre 12 --models rv3 --faces reverse,forward --offsets 0 | grep MAP_DONE
$P -c "
import torch
for f in range(4):
    sd=torch.load('$T/tex63_rows_fold%d.pt'%f, map_location='cpu'); torch.save({'state': sd, 'dil': (1,2,4,8,8,4,2,1)}, '$T/tex61_fold%d.pt'%f)
"
$P $S/texapply.py tex_all.pt $T/app NHS27=$T/NHS_stack.npy:auto | tail -1
for f in 0 1 2 3; do $P $S/texapply.py tex61_fold$f.pt $T/app NHS61f$f=$T/NHS_stack.npy:auto | tail -1; done
echo NHM_CHAIN_DONE
