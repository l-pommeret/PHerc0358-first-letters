#!/bin/bash
# x5_post2.sh : after the reader chain of the final mesh, four branches in parallel:
#   A  evidence (per-sign responses, zones, agreement with earlier surfaces, figures)
#   B  graft statistics -> CT signature -> examination image and its controls
#   C  plates for the papyrologists and reader/control panels
#   D  neutral review set
cd /dev/shm/pommeret_fable0358_x5
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/people/pommeret/vesuvius/agents/fable0358_x5/scripts; N=PHerc0358_siteB_X5; T=XJ
until grep -q X5_FINAL_DONE logs/final_XJ.log 2>/dev/null && grep -q POST1_DONE logs/post1.log 2>/dev/null; do sleep 10; done
mkdir -p planches evidence
# maps derived from the passes: mean of the 4 reversed-order passes, minimum over 5 depths (same formulas as x_evidence.py)
$PY - <<'P'
import numpy as np
L = lambda t: np.load('maps/XJ_%s.npz' % t)['array'].astype(np.float32); v = np.load('keep/XJ_meshchart.npz')['valid']; H, W = v.shape
fwc = np.nanmean(np.stack([L(t)[:H, :W] for t in ('rv3_o+00_forward', 'rv3_o-02_forward', 'rv3_o+02_forward', 'rv3_o+00_forward_r90')]), 0); np.savez_compressed('maps/XJ_cons_rv3tta_FORWARD.npz', array=fwc.astype(np.float16))
mn = np.min(np.stack([np.nan_to_num(L(t), nan=0.0)[:H, :W] for t in ('rv3_o-04_reverse', 'rv3_o-02_reverse', 'rv3_o+00_reverse', 'rv3_o+02_reverse', 'rv3_o+04_reverse')]), 0); np.savez_compressed('maps/XJ_min5_rv3.npz', array=np.where(v, mn, np.nan).astype(np.float16))
P
( $PY $S/x_evidence.py $T $N > logs/evidence_$T.log 2>&1; echo A_DONE ) &
( $PY $S/x5_grafts.py $T X6 > logs/grafts_$T.log 2>&1
  echo '{"K2 (halo above 0.42 at the place found by fable0358_plaque)": [2215, 2304, 2137, 2287]}' > private/${T}_extra_boxes.json
  $PY $S/x5_sig.py $T > logs/sig_$T.log 2>&1
  $PY $S/x_mkspecs.py $T $N > logs/specs_$T.log 2>&1
  for f in specs/${N}.json specs/${N}__*.json; do $PY $S/make_exam_image.py $f > logs/image_$(basename $f .json).log 2>&1; done; echo B_DONE ) &
( W=$($PY -c "
import json
j = json.load(open('/dev/shm/pommeret_fable0358_x5/examen/PHerc0358_siteB_X5.json')); R = {int(k): v['rect_chart_px_y0_y1_x0_x1'] for k, v in j['rows'].items()}
print('%d,%d,1480,2960 %d,%d,1320,3160' % (R[3][0] - 110, R[3][1] + 110, R[4][0] - 110, R[4][1] + 110))")
  R3=$(echo $W | cut -d' ' -f1); R4=$(echo $W | cut -d' ' -f2); echo "windows $R3 $R4" > logs/planches.log
  $PY $S/x_planche.py $T $N planches/${N}_zone_sans_annotation.png >> logs/planches.log 2>&1
  $PY $S/x_planche.py $T $N planches/${N}_rangee3_du_signe_du_flanc_a_la_haste_a_point_sans_annotation_x2.png $R3 2 >> logs/planches.log 2>&1
  $PY $S/x_planche.py $T $N planches/${N}_rangee4_du_signe_du_flanc_au_reste_de_la_rangee_sans_annotation_x2.png $R4 2 >> logs/planches.log 2>&1
  $PY $S/x5_avantapres.py $T $N planches/${N}_avant_apres_X3_X5_moitie_gauche_sans_annotation.png 1380,3220,1300,3300 1 >> logs/planches.log 2>&1
  SNAP=X6 $PY $S/rowfig.py $T $R3 evidence/${N}_rangee3_gauche_lecteurs_temoins_CT.png 1 "PHerc0358 site B, maillage X5 : rangée 3, du signe du flanc à la haste à point (ancienne plaque greffée)" >> logs/planches.log 2>&1
  SNAP=X6 $PY $S/rowfig.py $T $R4 evidence/${N}_rangee4_gauche_lecteurs_temoins_CT.png 1 "PHerc0358 site B, maillage X5 : rangée 4, du signe du flanc aux premiers signes de la branche basse (fond du pli greffé)" >> logs/planches.log 2>&1
  echo C_DONE ) &
( $PY $S/x5_mkneutral.py $T $N > logs/neutral.log 2>&1; NEUTRAL_Q64=1 $PY $S/neutral.py private/neutral_spec_PRIVATE.json >> logs/neutral.log 2>&1; echo D_DONE ) &
wait
echo POST2_DONE
