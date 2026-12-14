#!/bin/bash
# run_images_c.sh : the images of X5c whose reader maps arrived late (u3d256, TRACE and their reversed-order controls), then the comparison of X5c with X5 sign by sign for all readers.
S=/people/pommeret/vesuvius/agents/fable0358_x5b/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; export X5B_BASE=/dev/shm/pommeret_fable0358_x5b/x5c; cd $X5B_BASE; N=PHerc0358_siteB_X5c
$PY $S/z1_mkspecs_c.py > logs/specs_XK.log 2>&1
for f in specs/${N}__reader_u3d256.json specs/${N}__reader_u3d256_control_reversed_depth_order.json specs/${N}__reader_TRACE.json specs/${N}__reader_TRACE_control_reversed_depth_order.json; do $PY $S/make_exam_image.py $f > logs/image_$(basename $f .json).log 2>&1 || echo IMAGE_FAIL $f; done
$PY $S/d3_compare.py > logs/compare.log 2>&1 || echo COMPARE_FAIL
echo IMAGES_C_DONE
