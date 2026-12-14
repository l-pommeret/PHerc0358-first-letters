#!/bin/bash
# vc_check.sh : official tool vc_render_tifxyz (VC3D, remote public volume) on my tifxyz alone, 5 slices on a crop that holds added surface above row 1 (chart y 0-700, x 3100-3900)
cd /dev/shm/pommeret_fable0358_deroule
V=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr
export VC3D_RAM_CACHE=1
M=/workdir/pommeret/ink0306/prix_out/fable0358_deroule/surfaces/PHerc0358_siteB_X5b_deroule.tifxyz
/people/pommeret/vesuvius/agents/fable0358_x5b/scripts/vc_render_tifxyz -v $V --scale 1 -g 0 -s $M -n 5 --slice-step 1 --crop-x $1 --crop-y $2 --crop-width 800 --crop-height 700 --tif-output vcout --pyramid 0 --timeout 8 > tmp/vc.log 2>&1; echo VC_DONE $?
