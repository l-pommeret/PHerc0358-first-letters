#!/bin/bash
set -e
P=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts; M=/workdir/pommeret/ink0306/prix_out/fable0358_3/maps; T=/dev/shm/pommeret_fable0358_3; B=/workdir/pommeret/ink0306/prix_out/fable0358_3
cd $T
$P $S/wall_ref2.py wt_traces.npz c+0000 $T/W2_chart.npz -330,330 -1500 3100
W=$($P -c "import numpy as np; print(int(np.load('$T/W2_chart.npz')['u_len']))")
$P $S/render_field.py W2_chart.npz $T/W2_thick.npy --half 56 | tail -1
$P $S/crossings.py W2_thick.npy W2_layers.npz | tail -1
$P $S/peel.py W2_layers.npz W2_peel.npz --seed 330,$((W-1500)),56 --minpx 2500 --maxsurf 120 > $T/W2_peel.log 2>&1; grep "surface 1 " $T/W2_peel.log
IDS=$($P $S/wall_pick.py W2_peel.npz 330 56); echo "surfaces on the traced line: $IDS"
$P $S/surfstack.py W2_thick.npy W2_layers.npz W2_peel.npz $IDS $T/W2S --margin 40 | tail -2
$P - <<'PY'
import numpy as np
T='/dev/shm/pommeret_fable0358_3/'; c=np.load(T+'W2_chart.npz'); g=np.load(T+'W2S_geom.npz'); P=c['P'].astype(np.float32); N=c['N'].astype(np.float32); hs=g['hs']; Q=P-(hs-56)[None]*N
np.savez_compressed(T+'W2_Q_geom.npz', Q=Q.astype(np.float32), N=N.astype(np.float16), hs=hs, valid=g['valid'], support=g['support']); print('W2 Q', Q.shape, 'support mm2', g['support'].sum()*9.362e-3**2)
PY
H=$($P -c "import numpy as np; print(np.load('$T/W2_Q_geom.npz')['valid'].shape[0])")
$P $S/make_source_mesh.py W2_Q_geom.npz $T/W2src.tifxyz 0,$H,0,$W 12
timeout 900 $B/vcbin/flatboi $T/W2src.tifxyz --output=$T/W2flat.tifxyz --keep=20 50 --tol=0.0001 2>&1 | grep -E "Final stretch|Valid grid|Converged"
$P $S/render_thick.py W2flat.tifxyz $T/W2F_thick.npy --half 20 --seed 9137,3909,2446 | grep -E "MESH|seed pixel|RENDER_DONE"
$P $S/snap_flat.py W2F_thick.npy W2F_thick_geom.npz $T/W2F | tail -1
CUDA_VISIBLE_DEVICES=1 $P $S/infer_stack.py W2F_stack.npy $M W2F --centre 12 --models rv3 --faces reverse,forward --offsets 0 | grep MAP_DONE
CUDA_VISIBLE_DEVICES=1 $P $S/infer_stack.py W2F_stack.npy $M W2F --centre 12 --models rv3 --faces reverse --offsets -2,2 | grep MAP_DONE
echo W2_DONE
