#!/bin/bash
# grow_loop.sh PREFIX FIRST LAST [seam] : iterations keep/PREFIX{i-1}.npz -> keep/PREFIX{i}.npz
cd /workdir/pommeret/ink0306/prix_out/fable0358_flanc; S=/people/pommeret/vesuvius/agents/fable0358_flanc/scripts
P=$1; for i in $(seq $2 $3); do
  date +%H:%M:%S; NPROC=8 CT_THREADS=3 $S/relimb_iter3.sh keep/${P}$((i-1)).npz keep/${P}$i.npz ${P}$i 36 260 1.5 ${4:-0} || { echo FAILED $i; exit 1; }
done; echo LOOP_DONE
