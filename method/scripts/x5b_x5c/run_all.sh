#!/bin/bash
# run_all.sh "<block ids>" : the whole chain of X5b from the list of blocks to correct (indices in private/deviation_blocks_100.json; the first one must be the block of sign 6, which carries the bay)
S=/people/pommeret/vesuvius/agents/fable0358_x5b/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; cd /dev/shm/pommeret_fable0358_x5b; N=PHerc0358_siteB_X5b
$PY $S/d0_correction.py $1 > logs/d0.log 2>&1 || exit 1
$PY - <<'Q'
import numpy as np
C=np.load('keep/COR.npz'); np.savez_compressed('keep/COR_hs.npz', hs=C['hs'], w=C['w'], blab=C['blab'], bay=C['bay'])
Q
$PY $S/d1_reflat.py 150 > logs/d1.log 2>&1 || exit 1
$PY $S/m0_mesh.py surfaces/$N.tifxyz $N > logs/m0.log 2>&1 || exit 1
echo MESH_DONE
( $S/vc_check.sh > logs/vc_check.log 2>&1 ) &
$PY $S/s7_mesh2chart.py surfaces/$N.tifxyz keep/XK_meshchart.npz > logs/mesh2chart_XK.log 2>&1 || exit 1
$PY $S/q0_stack.py > logs/stack_XK.log 2>&1 || exit 1
$PY $S/z0_prep.py > logs/prep_XK.log 2>&1 || exit 1
echo STACK_DONE
$S/run_readers.sh XK > logs/readers_XK.log 2>&1
$PY - <<'Q'
import numpy as np
L = lambda t: np.load('maps/XK_%s.npz' % t)['array'].astype(np.float32); v = np.load('keep/XK_meshchart.npz')['valid']; H, W = v.shape
fwc = np.nanmean(np.stack([L(t)[:H, :W] for t in ('rv3_o+00_forward', 'rv3_o-02_forward', 'rv3_o+02_forward', 'rv3_o+00_forward_r90')]), 0); np.savez_compressed('maps/XK_cons_rv3tta_FORWARD.npz', array=fwc.astype(np.float16))
mn = np.min(np.stack([np.nan_to_num(L(t), nan=0.0)[:H, :W] for t in ('rv3_o-04_reverse', 'rv3_o-02_reverse', 'rv3_o+00_reverse', 'rv3_o+02_reverse', 'rv3_o+04_reverse')]), 0); np.savez_compressed('maps/XK_min5_rv3.npz', array=np.where(v, mn, np.nan).astype(np.float16))
Q
echo READERS_DONE
KGON=8 $PY $S/x_zone.py XK private/signdef_X5.json private/XK_signs_zone.json XKs > logs/zone_XK.log 2>&1
$PY $S/z1_mkspecs.py > logs/specs_XK.log 2>&1
for f in specs/$N.json specs/${N}__*.json; do $PY $S/make_exam_image.py $f > logs/image_$(basename $f .json).log 2>&1 || echo IMAGE_FAIL $f; done
echo IMAGES_DONE
wait
$PY $S/c7_vccheck.py > logs/vccheck_XK.log 2>&1
$S/run_s6.sh > logs/run_s6.log 2>&1
$PY $S/d2_sign6.py > logs/sign6_table.log 2>&1
$PY $S/d3_compare.py > logs/compare.log 2>&1
$PY $S/c9_closure.py > logs/closure.log 2>&1
echo ALL_DONE
