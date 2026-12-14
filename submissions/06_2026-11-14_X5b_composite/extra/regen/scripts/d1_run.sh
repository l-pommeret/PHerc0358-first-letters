#!/bin/bash
# d1_run.sh : render the geom chart stack (+-11 planes) with a private CT cache in /dev/shm, then inkfond A inference, then images
T=/dev/shm/pommeret_deroule_inkfond; C=$T/code; mkdir -p $C $T/cache /workdir/pommeret/ink0306/prix_out/deroule_inkfond
S=/workdir/pommeret/ink0306/prix_out/modeles_zone/scripts
cd $C && nice -n 5 /people/pommeret/vesuvius/venv-ink-leguin/bin/python render_par.py $T/chart.npz $T/stack.npy --half 11 --proc 6 || exit 1
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)
CUDA_VISIBLE_DEVICES=$G nice -n 5 /people/pommeret/vesuvius/venv-ink-leguin/bin/python $C/d2_infer.py || exit 1
nice -n 5 /people/pommeret/vesuvius/venv-ink-leguin/bin/python $C/d3_images.py
echo ALL_DONE $(date +%H:%M)
