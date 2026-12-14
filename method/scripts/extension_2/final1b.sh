#!/bin/bash
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/dev/shm/pommeret_fable0358_geom/scripts; cd /dev/shm/pommeret_fable0358_geom; O=/workdir/pommeret/ink0306/prix_out/fable0358_geom
$PY $S/patch_maps.py tube_o+00_reverse tube_o+00_forward | tail -4
$PY $S/table_status.py keep/Gx $O/private/reader_response_by_status_and_exposure.json > logs/table_status.txt; tail -1 logs/table_status.txt
$PY $S/marks.py keep/Gx $O/private/marks_everything_followed.json --ref cons_rv3tta --min 0.25 > logs/marks_all.txt; head -1 logs/marks_all.txt
$PY $S/marks.py keep/Gc $O/private/marks_supported_surface.json --ref cons_rv3tta --min 0.25 > logs/marks_sup.txt; head -1 logs/marks_sup.txt
$PY $S/rows_table.py keep/Gc $O/private/rows_supported_surface.json > logs/rows_sup.txt
$PY $S/rows_table.py keep/Gx $O/private/rows_everything_followed.json > logs/rows_all.txt
$PY $S/mkspecs.py > /dev/null
for f in tmp/spec_*.json; do $PY $S/make_global_image.py $f | tail -1; done
$PY $S/plates.py planches | tail -2
$PY $S/plate_box.py signes_a_droite_de_la_rangee_1 600,1600,5300,6750 "signes à droite de la rangée 1 (face ancrée par le test de retour ordonné)"
$PY $S/plate_box.py haste_de_la_rangee_0 0,750,3000,4000 "haste de la rangée 0 (face de F1 du second passage)"
$PY $S/plate_box.py flanc_eloigne_rangees_1_a_4 500,3200,-900,1100 "flanc éloigné, rangées 1 à 4"
echo FINAL1B_DONE
