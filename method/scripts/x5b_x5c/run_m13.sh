#!/bin/bash
# run_m13.sh : window of the mark at the left end of row 2 on X5c (y 1300-1720, x 1560-2160).
#  (1) slab of +-40 voxels rendered from the mesh X5c alone -> Reader V3 from -16 to +16 voxels (read order), reversed order at 5 depths, permuted planes at 3 depths
#  (2) the 25 slices rendered by the official tool vc_render_tifxyz from the mesh X5c alone -> Reader V3 (0, +-2, +-4, rotated input), reversed order, permuted planes
#  (3) the same window on X5b (slab +-40 from the chart of X5b): Reader V3 from -16 to +16 (where is the ink of the ridge seen from the old surface?), reversed order at 3 depths
S=/people/pommeret/vesuvius/agents/fable0358_x5b/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; B=/dev/shm/pommeret_fable0358_x5b; cd $B/x5c
$PY - <<'P'
import numpy as np
a, b, c, d = 1300, 1720, 1560, 2160
for src, out in (('keep/XK_meshchart.npz', 'keep/M13_chart.npz'), ('/dev/shm/pommeret_fable0358_x5b/keep/XK_meshchart.npz', 'keep/M13b_chart.npz')):
    k = np.load(src); np.savez(out, P=k['P'][:, a:b, c:d], N=k['N'][:, a:b, c:d].astype(np.float32), valid=k['valid'][a:b, c:d], win=np.array([a, b, c, d]))
P
for T in M13 M13b; do
$PY $S/render_par.py keep/${T}_chart.npz keep/${T}_slab.npy --half 40 --proc 6 | tail -1
$PY - $T <<'P'
import numpy as np, sys
T = sys.argv[1]; st = np.load('keep/%s_slab.npy' % T, mmap_mode='r+'); v = np.load('keep/%s_chart.npz' % T)['valid']
for i in range(st.shape[0]):
    a = np.array(st[i]); a[~v] = 0; a[(a == 0) & v] = 1; st[i] = a
st.flush()
if T == 'M13': X = np.load('keep/XK_stack.npy', mmap_mode='r'); print('local slab centre planes = whole-chart stack:', bool((np.asarray(st[28:53]) == np.asarray(X[:, 1300:1720, 1560:2160])).all()))
P
done
G="$S/gpu_infer.sh keep/M13_slab.npy maps M13 --centre 40"
$G --models rv3 --faces reverse --offsets=-16,-14,-12,-10,-8,-6,-4,-2,0,2,4,6,8,10,12,14,16
$G --models rv3 --faces forward --offsets=-8,-4,0,4,8
$G --models rv3 --faces reverse --shuffle --offsets=-4,0,4
$G --models tube,u3d,trace --faces reverse,forward --offsets=0
G="$S/gpu_infer.sh keep/M13b_slab.npy maps M13b --centre 40"
$G --models rv3 --faces reverse --offsets=-16,-14,-12,-10,-8,-6,-4,-2,0,2,4,6,8,10,12,14,16
$G --models rv3 --faces forward --offsets=-12,0,12   # -12 = level of the top of the ridge seen from the old surface
if [ -f keep/VC25_stack.npy ]; then
G="$S/gpu_infer.sh keep/VC25_stack.npy maps VC25 --centre 12"
$G --models rv3 --faces reverse --offsets=0,-2,2,-4,4
$G --models rv3 --faces reverse --rot90 --offsets=0
$G --models rv3 --faces forward --offsets=0
$G --models rv3 --faces reverse --shuffle --offsets=0
fi
echo RUN_M13_DONE
