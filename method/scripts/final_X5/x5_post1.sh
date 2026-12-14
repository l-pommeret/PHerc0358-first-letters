#!/bin/bash
# x5_post1.sh : as soon as the Reader V3 consensus of the final mesh exists: signs and zone, draft examination image (gives the window and the rows)
cd /dev/shm/pommeret_fable0358_x5
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/people/pommeret/vesuvius/agents/fable0358_x5/scripts
until grep -q "RV3_DONE XJ" logs/final_XJ.log 2>/dev/null; do sleep 10; done
KGON=8 $PY $S/x_zone.py XJ private/signdef_X5.json private/XJ_signs_zone.json X6 > logs/zone_XJ.log 2>&1
$PY $S/x_mkspecs.py XJ PHerc0358_siteB_X5 > logs/specs_XJ.log 2>&1
$PY $S/make_exam_image.py specs/PHerc0358_siteB_X5.json > logs/image_main_draft.log 2>&1
echo POST1_DONE
