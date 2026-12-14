#!/bin/bash
# Priyank Aranke's released ink model (studio-softloss-20261023, PHerc 211 First Letters winner) on PHerc0358 F1, read + reversed-depth control
set -e
S=/workdir/pommeret/ink0306/ext/priyank_studio; O=/workdir/pommeret/ink0306/prix_out/priyank_F1; mkdir -p $O $S/.inference
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python
W=$S/.inference/studio-softloss-20261023-ema.safetensors
[ -s $W ] || curl -sSL -o $W https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/download/studio-softloss-20261023/studio-softloss-20261023-ema.safetensors
ls -la $W
$PY - <<'EOP'
import numpy as np
s=np.load('/dev/shm/pommeret_deroule_inkfond/stack.npy',mmap_mode='r')   # 23 planes, surface at index 11 (Rectina used 19 down to 3)
O='/workdir/pommeret/ink0306/prix_out/priyank_F1/'
c=np.ascontiguousarray(s[4:20,1700:4700,2400:5800])                    # planes 4..19 = offsets -7..+8
np.save(O+'planes16_read.npy',np.ascontiguousarray(c[::-1]))          # 19 down to 4, as Priyank's "23 down to 8" (offsets +8..-7)
np.save(O+'planes16_reversed.npy',c)                                   # control: depth order flipped
np.save(O+'surface_mid.npy',np.ascontiguousarray(s[9:14,1700:4700,2400:5800].mean(0).astype(np.float32)))
print('planes ready',c.shape,c.dtype)
EOP
cd $S
for m in read reversed; do
  CUDA_VISIBLE_DEVICES=0 $PY infer_release.py --input $O/planes16_$m.npy --output $O/ink_$m.npy --checkpoint $W > $O/log_$m.txt 2>&1 || { echo ECHEC $m; tail -20 $O/log_$m.txt; exit 1; }
  echo fait $m
done
echo FINI
