#!/bin/bash
# r1_run.sh : download Rectina m1-m4 (public HF, evilaliv3/rectina) to /dev/shm, check sha256, run them on the geom chart (read + reversed)
R=/dev/shm/pommeret_rectina; T=/dev/shm/pommeret_deroule_inkfond; cd $R || exit 1
while read p sha; do mkdir -p $(dirname $p); [ -s $p ] || curl -sfL "https://huggingface.co/evilaliv3/rectina/resolve/main/$p" -o $p || { echo "DL_FAIL $p"; exit 1; }
  echo "$sha  $p" | sha256sum -c - || exit 1; done < sha.txt
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1); echo "GPU $G"
CUDA_VISIBLE_DEVICES=$G nice -n 5 /people/pommeret/vesuvius/venv-ink-leguin/bin/python $T/code/d2_infer_rectina.py m4 m2 m3 m1 || exit 1
echo ALL_DONE $(date +%H:%M)
