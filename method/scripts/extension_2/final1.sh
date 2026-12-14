#!/bin/bash
# final1.sh : assembly of the four second-pass windows on the global canvas, tables, marks, images, plates
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/dev/shm/pommeret_fable0358_geom/scripts; cd /dev/shm/pommeret_fable0358_geom; O=/workdir/pommeret/ink0306/prix_out/fable0358_geom; mkdir -p $O/private
$PY $S/assembleG.py keep/Gc cert T=T2 B=B2 R=R2 L=L2 2>&1 | grep -v "^map" 
$PY $S/assembleG.py keep/Gx all T=T2 B=B2 R=R2 L=L2 2>&1 | grep -v "^map"
$PY $S/table_status.py keep/Gx $O/private/reader_response_by_status_and_exposure.json
$PY $S/marks.py keep/Gx $O/private/marks_everything_followed.json --ref cons_rv3tta --min 0.25 > logs/marks_all.txt; head -1 logs/marks_all.txt
$PY $S/marks.py keep/Gc $O/private/marks_supported_surface.json --ref cons_rv3tta --min 0.25 > logs/marks_sup.txt; head -1 logs/marks_sup.txt
$PY $S/rows_table.py keep/Gc $O/private/rows_supported_surface.json > logs/rows_sup.txt
$PY $S/rows_table.py keep/Gx $O/private/rows_everything_followed.json > logs/rows_all.txt
$PY $S/mkspecs.py > /dev/null
for f in tmp/spec_*.json; do $PY $S/make_global_image.py $f | tail -1; done
$PY $S/plates.py planches | tail -3
echo FINAL1_DONE
