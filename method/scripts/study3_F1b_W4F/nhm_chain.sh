#!/bin/bash
# re-render the known NHM face with the same chain as F1 (thick slab, crossings, peel, surface stack), then Reader V3 and the F1-trained texture classifiers
set -e
P=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts; M=/workdir/pommeret/ink0306/prix_out/fable0358_3/maps; T=/dev/shm/pommeret_fable0358_3
cd $T
$P $S/render_thick.py /workdir/pommeret/ink0306/prix_out/fable0358/surfaces/PHerc0358_fable_nhm_c001.tifxyz $T/NH_thick.npy --half 40 --seed 8668,3614,4661 | tail -2
$P - <<'PY'
import numpy as np
st=np.load('/dev/shm/pommeret_fable0358_3/NH_thick.npy', mmap_mode='r+'); g=np.load('/dev/shm/pommeret_fable0358_3/NH_thick_geom.npz'); y,x=g['seed_pixel']
prof=np.asarray(st[:, max(0,y-20):y+20, max(0,x-20):x+20]).reshape(st.shape[0],-1).mean(1); print('profile at seed (plane 0..80 step 5):', prof[::5].round(0))
lo=prof[25:38].mean(); hi=prof[42:55].mean(); print('mean planes 25-37', lo, 'planes 42-54', hi)
if lo>hi:
    print('FLIP: air is at higher indices'); a=np.asarray(st)[::-1].copy(); st[:]=a; st.flush(); open('/dev/shm/pommeret_fable0358_3/NH_flipped','w').write('1')
PY
$P $S/crossings.py NH_thick.npy NH_layers.npz | tail -1
SEED=$($P -c "import numpy as np; g=np.load('$T/NH_thick_geom.npz'); y,x=g['seed_pixel']; print(f'{y},{x},40')")
$P $S/peel.py NH_layers.npz NH_peel.npz --seed $SEED --minpx 3000 --maxsurf 40 | head -4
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
