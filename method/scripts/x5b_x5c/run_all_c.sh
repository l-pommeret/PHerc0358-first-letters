#!/bin/bash
# run_all_c.sh : the chain of X5c after its mesh is written (d0_correction.py "0 10 11 33 42 41 44", d1_reflat.py, m0_mesh_c.py, in x5c/).  Reference = X5b (chart and stack), so that everything is X5b outside the new parts.
S=/people/pommeret/vesuvius/agents/fable0358_x5b/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; B=/dev/shm/pommeret_fable0358_x5b; export X5B_BASE=$B/x5c; cd $X5B_BASE; N=PHerc0358_siteB_X5c
( $S/vc_check_c.sh > logs/vc_check.log 2>&1 ) &
$PY $S/s7_mesh2chart.py surfaces/$N.tifxyz keep/XK_meshchart.npz > logs/mesh2chart_XK.log 2>&1 || exit 1
BASE_CHART=$B/keep/XK_meshchart.npz BASE_STACK=$B/keep/XK_stack.npy $PY $S/q0_stack.py > logs/stack_XK.log 2>&1 || exit 1
$PY - <<'P'
import numpy as np
a = np.load('keep/XK_changed_mask.npy'); np.save('keep/XK_changed_vs_X5b.npy', a); b = np.load('/dev/shm/pommeret_fable0358_x5b/keep/XK_changed_mask.npy'); np.save('keep/XK_changed_vs_X5.npy', a | b); np.save('keep/XK_changed_mask.npy', a | b)
print('chart differs from X5b on %.2f mm2 ; from X5 on %.2f mm2' % (a.sum() * 9.362e-3 ** 2, (a | b).sum() * 9.362e-3 ** 2))
P
$PY $S/z0_prep.py > logs/prep_XK.log 2>&1 || exit 1
echo STACK_DONE
$S/run_readers.sh XK > logs/readers_XK.log 2>&1
$PY - <<'P'
import numpy as np
L = lambda t: np.load('maps/XK_%s.npz' % t)['array'].astype(np.float32); v = np.load('keep/XK_meshchart.npz')['valid']; H, W = v.shape
fwc = np.nanmean(np.stack([L(t)[:H, :W] for t in ('rv3_o+00_forward', 'rv3_o-02_forward', 'rv3_o+02_forward', 'rv3_o+00_forward_r90')]), 0); np.savez_compressed('maps/XK_cons_rv3tta_FORWARD.npz', array=fwc.astype(np.float16))
mn = np.min(np.stack([np.nan_to_num(L(t), nan=0.0)[:H, :W] for t in ('rv3_o-04_reverse', 'rv3_o-02_reverse', 'rv3_o+00_reverse', 'rv3_o+02_reverse', 'rv3_o+04_reverse')]), 0); np.savez_compressed('maps/XK_min5_rv3.npz', array=np.where(v, mn, np.nan).astype(np.float16))
P
echo READERS_DONE
KGON=8 $PY $S/x_zone.py XK private/signdef_X5.json private/XK_signs_zone.json XKs > logs/zone_XK.log 2>&1
$PY $S/z1_mkspecs_c.py > logs/specs_XK.log 2>&1
for f in specs/$N.json specs/${N}__*.json; do $PY $S/make_exam_image.py $f > logs/image_$(basename $f .json).log 2>&1 || echo IMAGE_FAIL $f; done
echo IMAGES_DONE
wait
$PY $S/c7_vccheck_c.py > logs/vccheck_XK.log 2>&1
$S/run_m13.sh > logs/run_m13.log 2>&1
$PY $S/d3_compare.py > logs/compare.log 2>&1
$PY $S/c9_closure.py > logs/closure.log 2>&1
echo ALL_DONE
