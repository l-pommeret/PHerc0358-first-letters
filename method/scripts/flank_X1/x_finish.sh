#!/bin/bash
# x_finish.sh TAG NAME SIGNDEF SNAPTAG : zone -> specs -> examination image and controls -> evidence -> neutral set
set -e
cd /workdir/pommeret/ink0306/prix_out/fable0358_flanc; S=/people/pommeret/vesuvius/agents/fable0358_flanc/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python
T=$1; NAME=$2; SD=$3; SN=$4
$PY $S/x_zone.py $T $SD private/${T}_signs_zone.json $SN > logs/zone_$T.log 2>&1
$PY $S/x_mkspecs.py $T $NAME
for f in specs/${NAME}*.json; do $PY $S/make_exam_image.py $f > logs/image_$(basename $f .json).log 2>&1 || { echo IMAGE_FAILED $f; tail -3 logs/image_$(basename $f .json).log; }; done
echo IMAGES_DONE
$PY $S/x_evidence.py $T $NAME > logs/evidence_$T.log 2>&1 || { echo EVIDENCE_FAILED; tail -5 logs/evidence_$T.log; }
echo FINISH_DONE $T
