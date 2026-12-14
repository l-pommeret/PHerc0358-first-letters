#!/bin/bash
# official tool vc_render_tifxyz (VC3D 66cb7c4, remote public volume) on the mesh X5b alone:
#  (a) 5 slices on a crop that holds the three corrections and their re-flattened surroundings (x 1300-2640, y 1900-2800)
#  (b) 25 slices on the sign-6 window (x 1380-2080, y 1940-2700), to be read by the frozen reader
S=/people/pommeret/vesuvius/agents/fable0358_x5b/scripts; cd /dev/shm/pommeret_fable0358_x5b
V=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr
export VC3D_RAM_CACHE=1
M=/dev/shm/pommeret_fable0358_x5b/surfaces/PHerc0358_siteB_X5b.tifxyz
$S/vc_render_tifxyz -v $V --scale 1 -g 0 -s $M -n 5 --slice-step 1 --crop-x 1300 --crop-y 1900 --crop-width 1340 --crop-height 900 --tif-output vcout_a --pyramid 0 --timeout 8 > logs/vc_a.log 2>&1; echo VC_DONE a $?
$S/vc_render_tifxyz -v $V --scale 1 -g 0 -s $M -n 25 --slice-step 1 --crop-x 1380 --crop-y 1940 --crop-width 700 --crop-height 760 --tif-output vcout_b --pyramid 0 --timeout 8 > logs/vc_b.log 2>&1; echo VC_DONE b $?
