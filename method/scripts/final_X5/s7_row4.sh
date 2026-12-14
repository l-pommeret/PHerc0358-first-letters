#!/bin/bash
# s7_row4.sh : second graft (bottom of the fold at row 4) -> placed between the two limbs WITHOUT moving them (first solve skipped, the graft alone is relaxed between
# the held limbs: nothing unmeasured ties the limbs, as in fable0358_flanc2) -> new chart -> labels carried, graft re-centred on the interface where there is one.
set -e
cd /dev/shm/pommeret_fable0358_x5
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/people/pommeret/vesuvius/agents/fable0358_x5/scripts; F2=/workdir/pommeret/ink0306/prix_out/fable0358_flanc2
$PY $S/s2b_graft4.py patch4.npz X6s > logs/graft4.log 2>&1
$PY $S/f2x_fibflat.py keep/X6s_geom.npz keep/X6s_geom.npz $F2/keep/XG_fibP.npz keep/ff6.npz --lam 30 --iters 0 --cut none --exclude keep/X6s_graft4.npy --wblock 0.15 --sig 2 --region 0,99999,0,2860 --pinx 2860 --fixw5 1 --zeroang --nofib keep/X6s_nofib.npy > logs/fibflat_6.log 2>&1
$PY $S/f3_rechart.py keep/ff6.npz keep/X6s_geom.npz keep/X6s_geom.npz keep/X6_raw.npz --pad 0 > logs/rechart_6.log 2>&1
$PY $S/s4b_snap4.py keep/X6_raw.npz keep/X6s_geom.npz keep/X6_geom.npz > logs/snap_X6.log 2>&1
rm -f keep/X6_raw.npz
echo ROW4_DONE
