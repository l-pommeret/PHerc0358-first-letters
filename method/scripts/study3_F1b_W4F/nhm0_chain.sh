#!/bin/bash
# same-chain anatomical negative: opposite wall of the NHM air pocket (nhm/c000), + neighbour lamellae stacks of the parallel study (read-only)
set -e
P=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts; M=/workdir/pommeret/ink0306/prix_out/fable0358_3/maps; T=/dev/shm/pommeret_fable0358_3
cd $T
$P $S/render_thick.py /workdir/pommeret/ink0306/prix_out/fable0358/surfaces/PHerc0358_fable_nhm_c000.tifxyz $T/N0_thick.npy --half 40 --seed 8668,3614,4661 | tail -1
$P - <<'PY'
import numpy as np
st=np.load('/dev/shm/pommeret_fable0358_3/N0_thick.npy', mmap_mode='r+'); g=np.load('/dev/shm/pommeret_fable0358_3/N0_thick_geom.npz'); y,x=g['seed_pixel']
prof=np.asarray(st[:, max(0,y-20):y+20, max(0,x-20):x+20]).reshape(st.shape[0],-1).mean(1); lo=prof[25:38].mean(); hi=prof[42:55].mean(); print('profile', prof[::5].round(0), lo, hi)
if lo>hi:
    print('FLIP'); a=np.asarray(st)[::-1].copy(); st[:]=a; st.flush()
PY
$P $S/crossings.py N0_thick.npy N0_layers.npz | tail -1
SEED=$($P -c "import numpy as np; g=np.load('$T/N0_thick_geom.npz'); y,x=g['seed_pixel']; print(f'{y},{x},40')")
$P $S/peel.py N0_layers.npz N0_peel.npz --seed $SEED --minpx 3000 --maxsurf 40 > $T/N0_peel.log 2>&1; grep "surface 1 " $T/N0_peel.log
$P $S/surfstack.py N0_thick.npy N0_layers.npz N0_peel.npz 1 $T/N0S --margin 40 | tail -2
CUDA_VISIBLE_DEVICES=1 $P $S/infer_stack.py N0S_stack.npy $M N0S --centre 12 --models rv3 --faces reverse --offsets 0 | grep MAP_DONE
U=/workdir/pommeret/ink0306/prix_out/etude0358_3_sol/keep
for f in 0 1 2 3; do $P $S/texapply.py tex61_fold$f.pt $T/app N0S61f$f=$T/N0S_stack.npy U1F61f$f=$U/U1F_stack.npy U2F61f$f=$U/U2F_stack.npy | tail -3; done
echo N0_CHAIN_DONE
