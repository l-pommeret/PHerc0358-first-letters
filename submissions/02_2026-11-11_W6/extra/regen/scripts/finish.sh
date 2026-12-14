#!/bin/bash
# finish.sh : after w6_zone.py -> specs, image and controls, evidence, neutral lot, submission folder, checksums
set -e
cd /workdir/pommeret/ink0306/prix_out/fable0358_finale
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/people/pommeret/vesuvius/agents/fable0358_finale/scripts; export MPLCONFIGDIR=/dev/shm/pommeret_fable0358_finale/tmp
$PY $S/mkspecs.py
for k in "" __control_reversed_depth_order __control_permuted_planes __single_pass; do $PY $S/make_submission_image.py specs/PHerc0358_siteB_W6$k.json > /dev/null; done
echo IMAGES_DONE
$PY $S/w6_evidence.py > logs/evidence.log 2>&1
echo EVIDENCE_DONE
rm -f neutral/*.png; $PY $S/mkneutral.py; $PY $S/neutral.py private/neutral_spec_PRIVATE.json
cp evidence/*.png soumission_W6/validation/figures/
cp private/W6_evidence.json soumission_W6/validation/evidence_signs_zones_fibres.json; cp private/W6_signs_zone.json soumission_W6/validation/signs_and_zone.json
cp private/W6_compare.json soumission_W6/validation/comparison_with_earlier_surfaces.json; cp specs/*.json soumission_W6/repro/specs/; cp private/W6_signs_zone.json soumission_W6/repro/specs/
for f in s1_source_mesh.py s3_flat2chart.py render_par.py peel_stack.py snaplib.py ct.py s6_export_mesh.py s7_mesh2chart.py infer_stack.py gpu_infer.sh fastink_local.py consensus.py chain_w6.sh finish.sh metriclib.py w6lib.py w6_zone.py w6_compare.py w6_evidence.py mkspecs.py make_submission_image.py mkneutral.py neutral.py; do cp $S/$f soumission_W6/repro/scripts/; done
(cd soumission_W6/final && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
echo FINISH_DONE
