#!/bin/bash
# vc_check_c.sh : official tool vc_render_tifxyz (VC3D 66cb7c4, remote public volume) on the mesh X5c alone:
#  (a) 5 slices on a crop that holds the two ridges at the left end of row 2 and their re-flattened surroundings (x 1400-2060, y 1220-1700)
#  (b) 25 slices on the window of the mark at the left end of row 2 (x 1560-2160, y 1300-1720), to be read by the frozen reader
#  (c) 5 slices on the crop of X5b's check (x 1300-2640, y 1900-2800): the sign-6 correction must come out as on X5b
S=/people/pommeret/vesuvius/agents/fable0358_x5b/scripts; cd /dev/shm/pommeret_fable0358_x5b/x5c
V=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr
export VC3D_RAM_CACHE=1
M=/dev/shm/pommeret_fable0358_x5b/x5c/surfaces/PHerc0358_siteB_X5c.tifxyz
$S/vc_render_tifxyz -v $V --scale 1 -g 0 -s $M -n 5 --slice-step 1 --crop-x 1400 --crop-y 1220 --crop-width 660 --crop-height 480 --tif-output vcout_a --pyramid 0 --timeout 8 > logs/vc_a.log 2>&1; echo VC_DONE a $?
$S/vc_render_tifxyz -v $V --scale 1 -g 0 -s $M -n 25 --slice-step 1 --crop-x 1560 --crop-y 1300 --crop-width 600 --crop-height 420 --tif-output vcout_b --pyramid 0 --timeout 8 > logs/vc_b.log 2>&1; echo VC_DONE b $?
$S/vc_render_tifxyz -v $V --scale 1 -g 0 -s $M -n 5 --slice-step 1 --crop-x 1300 --crop-y 1900 --crop-width 1340 --crop-height 900 --tif-output vcout_c --pyramid 0 --timeout 8 > logs/vc_c.log 2>&1; echo VC_DONE c $?
