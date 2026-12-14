#!/bin/bash
# bt.sh NAME STATE CERT PATCH ROI [SHIFT] : ordered return test. Keep only PATCH of the certified followed surface, let the follower free in ROI (same settings as production),
# apply the same certification (tears, corridors, from the patch), and measure where the linked part arrives on X5b.
S=/people/pommeret/vesuvius/agents/fable0358_deroule/scripts; PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; cd /dev/shm/pommeret_fable0358_deroule
N=$1; SH=""; [ -n "$6" ] && SH="--shift $6"
$PY $S/mkpatch.py $2 states/$N.npz $4 "$5" --cert $3 $SH | tail -2 || exit 1
MAXRUN=10 NPROC=4 $PY $S/grow.py loop states/$N.npz states/$N $N ${ITERS:-9} 36 160 1.0 1 3.0 | grep "LOOP_DONE\|rror"
rm -f states/$N.npz states/${N}_pre.npz
$PY $S/certify.py states/${N}_last.npz tmp/${N}_cert.npz | tail -1
echo "ALL followed points facing X5b:"; $PY $S/offsets.py states/${N}_last.npz --new
echo "LINKED points facing X5b:"; $PY $S/offsets.py states/${N}_last.npz --new --mask tmp/${N}_cert.npz
echo BT_DONE $N
