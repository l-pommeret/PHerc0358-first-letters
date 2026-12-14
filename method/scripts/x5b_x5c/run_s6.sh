#!/bin/bash
# run_s6.sh : sign-6 window of X5b (y 1940-2700, x 1380-2080).
#  (1) slab of +-40 voxels rendered from the mesh X5b alone -> Reader V3 from -16 to +16 voxels (read order), reversed order at 5 depths, permuted planes at 3 depths
#  (2) the 25 slices rendered by the official tool vc_render_tifxyz from the mesh X5b alone -> Reader V3 (0, +-2, +-4, rotated input), reversed order, permuted planes
S=/people/pommeret/vesuvius/agents/fable0358_x5b/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; cd /dev/shm/pommeret_fable0358_x5b
$PY - <<'Q'
import numpy as np
k = np.load('keep/XK_meshchart.npz'); a, b, c, d = 1940, 2700, 1380, 2080
np.savez('keep/S6_chart.npz', P=k['P'][:, a:b, c:d], N=k['N'][:, a:b, c:d].astype(np.float32), valid=k['valid'][a:b, c:d], win=np.array([a, b, c, d]))
Q
$PY $S/render_par.py keep/S6_chart.npz keep/S6_slab.npy --half 40 --proc 6 | tail -1
$PY - <<'Q'
import numpy as np
st = np.load('keep/S6_slab.npy', mmap_mode='r+'); v = np.load('keep/S6_chart.npz')['valid']
for i in range(st.shape[0]):
    a = np.array(st[i]); a[~v] = 0; a[(a == 0) & v] = 1; st[i] = a
st.flush(); X = np.load('keep/XK_stack.npy', mmap_mode='r'); print('local slab centre planes = whole-chart stack:', bool((np.asarray(st[28:53]) == np.asarray(X[:, 1940:2700, 1380:2080])).all()))
Q
G="$S/gpu_infer.sh keep/S6_slab.npy maps S6 --centre 40"
$G --models rv3 --faces reverse --offsets=-16,-14,-12,-10,-8,-6,-4,-2,0,2,4,6,8,10,12,14,16
$G --models rv3 --faces forward --offsets=-8,-4,0,4,8
$G --models rv3 --faces reverse --shuffle --offsets=-4,0,4
G="$S/gpu_infer.sh keep/VC25_stack.npy maps VC25 --centre 12"
$G --models rv3 --faces reverse --offsets=0,-2,2,-4,4
$G --models rv3 --faces reverse --rot90 --offsets=0
$G --models rv3 --faces forward --offsets=0
$G --models rv3 --faces reverse --shuffle --offsets=0
echo RUN_S6_DONE
