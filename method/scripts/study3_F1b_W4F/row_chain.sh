#!/bin/bash
# row_chain.sh TRACES.npz KEY VC NAME [SMIN] : whole-row band around the section traced at v = VC (flat part of F1 from its own chart + traced fold and wall),
# thick slab, peel, union of the surfaces lying on the traced line, flatboi, render on the flattened mesh, snap, Reader V3 (4 passes + forward)
P=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts; M=/workdir/pommeret/ink0306/prix_out/fable0358_3/maps; T=/dev/shm/pommeret_fable0358_3; B=/workdir/pommeret/ink0306/prix_out/fable0358_3
TR=$1; KEY=$2; VC=$3; N=$4; SMIN=${5:--1500}
cd $T || exit 1
$P $S/wall_ref2.py $TR $KEY $T/${N}_chart.npz $((VC-330)),$((VC+330)) $SMIN 5200 $VC || exit 1
W=$($P -c "import numpy as np; print(int(np.load('$T/${N}_chart.npz')['u_len']))")
$P $S/render_field.py ${N}_chart.npz $T/${N}_thick.npy --half 56 | tail -1
$P $S/crossings.py ${N}_thick.npy ${N}_layers.npz | tail -1
$P $S/peel.py ${N}_layers.npz ${N}_peel.npz --seed 330,$((W-1500)),56 --minpx 2500 --maxsurf 250 > $T/${N}_peel.log 2>&1; grep -E "^surface 1 |^surfaces" $T/${N}_peel.log
IDS=$($P $S/wall_pick.py ${N}_peel.npz 330 56); echo "surfaces on the traced line: $IDS"
$P $S/surfstack.py ${N}_thick.npy ${N}_layers.npz ${N}_peel.npz $IDS $T/${N}S --margin 40 | tail -2
$P - <<PY
import numpy as np
T='$T/'; c=np.load(T+'${N}_chart.npz'); g=np.load(T+'${N}S_geom.npz'); P=c['P'].astype(np.float32); N=c['N'].astype(np.float32); hs=g['hs']; Q=P-(hs-56)[None]*N
np.savez_compressed(T+'${N}_Q_geom.npz', Q=Q.astype(np.float32), N=N.astype(np.float16), hs=hs, valid=g['valid'], support=g['support']); print('${N} Q', Q.shape, 'support mm2', g['support'].sum()*9.362e-3**2)
PY
H=$($P -c "import numpy as np; print(np.load('$T/${N}_Q_geom.npz')['valid'].shape[0])")
$P $S/make_source_mesh.py ${N}_Q_geom.npz $T/${N}src.tifxyz 0,$H,0,$W 12
PASTIX_NUM_THREADS=4 timeout 900 $B/vcbin/flatboi $T/${N}src.tifxyz --output=$T/${N}flat.tifxyz --keep=20 50 --tol=0.0001 2>&1 | grep -E "Final stretch|Valid grid|Converged"
SEEDZYX=$($P -c "
import numpy as np
c=np.load('$T/${N}_chart.npz'); g=np.load('$T/${N}S_geom.npz'); S=g['support']; ys,xs=np.nonzero(S[310:350]); 
k=np.argmax(xs); 
import sys
# a supported pixel of the flat part (right side of the chart) on the traced rows
sel=xs>int(0.6*S.shape[1]); i=np.nonzero(sel)[0][len(np.nonzero(sel)[0])//2] if sel.any() else k
p=c['P'][:,310+ys[i],xs[i]]; print('%d,%d,%d'%(p[0],p[1],p[2]))")
echo "seed zyx $SEEDZYX"
$P $S/render_thick.py ${N}flat.tifxyz $T/${N}F_thick.npy --half 20 --seed $SEEDZYX | grep -E "MESH|seed pixel|RENDER_DONE"
$P - <<PY
import numpy as np
T='$T/'; st=np.load(T+'${N}F_thick.npy', mmap_mode='r+'); g=dict(np.load(T+'${N}F_thick_geom.npz')); v=g['valid']; C=st.shape[0]//2
air=np.asarray(st[C-6:C-2]).astype(np.float32).mean(0)[v]; pap=np.asarray(st[C+2:C+6]).astype(np.float32).mean(0)[v]
fr=float((air<pap).mean()); print('orientation check: fraction of pixels darker on the air side', round(fr,3))
if fr<0.5:
    print('FLIP: the mesh normal was pointing into the papyrus; stack and normals reversed'); a=np.asarray(st)[::-1].copy(); st[:]=a; st.flush(); g['N']=(-g['N'].astype(np.float32)).astype(np.float16); np.savez_compressed(T+'${N}F_thick_geom.npz', **g)
PY
$P $S/snap_flat.py ${N}F_thick.npy ${N}F_thick_geom.npz $T/${N}F | tail -1
CUDA_VISIBLE_DEVICES=1 $P $S/infer_stack.py ${N}F_stack.npy $M ${N}F --centre 12 --models rv3 --faces reverse,forward --offsets 0 | grep MAP_DONE
CUDA_VISIBLE_DEVICES=1 $P $S/infer_stack.py ${N}F_stack.npy $M ${N}F --centre 12 --models rv3 --faces reverse --offsets -2,2 | grep MAP_DONE
CUDA_VISIBLE_DEVICES=1 $P $S/infer_stack.py ${N}F_stack.npy $M ${N}F --centre 12 --models rv3 --faces reverse --offsets 0 --rot90 | grep MAP_DONE
rm -f $T/${N}_thick.npy $T/${N}_layers.npz $T/${N}F_thick.npy
echo "ROW_DONE_$N"
