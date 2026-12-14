#!/bin/bash
# rt_all.sh TAG : return tests of one window (new cells with the shifted controls, then known-ground cells)
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; cd /dev/shm/pommeret_fable0358_geom
NPROC=${NPROC:-8} $PY scripts/rt.py $1 --shift > logs/rt_$1_new.log 2>&1
[ "$2" == "known" ] && NPROC=${NPROC:-8} $PY scripts/rt.py $1 --known > logs/rt_$1_known.log 2>&1
echo RT_ALL_DONE $1
