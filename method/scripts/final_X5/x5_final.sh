#!/bin/bash
# x5_final.sh : final mesh X5 (plate + bottom of the fold at row 4 grafted) from keep/X6_geom.npz -> stack -> readers and controls (tag XJ)
set -e
cd /dev/shm/pommeret_fable0358_x5
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/people/pommeret/vesuvius/agents/fable0358_x5/scripts
# the plate-only mesh keeps its maps under the tag XI and is renamed X5p
if [ -d surfaces/PHerc0358_siteB_X5.tifxyz ] && [ ! -d surfaces/PHerc0358_siteB_X5p.tifxyz ]; then
  mv surfaces/PHerc0358_siteB_X5.tifxyz surfaces/PHerc0358_siteB_X5p.tifxyz; sed -i 's/PHerc0358_siteB_X5"/PHerc0358_siteB_X5p"/g' surfaces/PHerc0358_siteB_X5p.tifxyz/meta.json
  mv keep/PHerc0358_siteB_X5_removed.npy keep/PHerc0358_siteB_X5p_removed.npy; mv keep/PHerc0358_siteB_X5_despiked.npy keep/PHerc0358_siteB_X5p_despiked.npy
fi
$PY - <<'P'
import numpy as np
from scipy import ndimage as ndi
g = np.load('keep/X6_geom.npz'); np.save('keep/X6_protect.npy', ndi.binary_dilation(g['graft'] | g['graft4'], iterations=4)); np.savez_compressed('keep/X6_labels.npz', src=g['src'], kind=g['kind'])
P
while [ "$(tail -1 logs/chain_XI.log)" != "FINAL_CHAIN_DONE XI" ]; do
  if ! kill -0 $(cat logs/chain_XI.pid) 2>/dev/null; then echo "XI chain not running"; break; fi
  sleep 20
done
$S/x3_chain.sh X6 PHerc0358_siteB_X5 XJ --repair --interior=180 --despike --protect=keep/X6_protect.npy
echo X5_FINAL_DONE
