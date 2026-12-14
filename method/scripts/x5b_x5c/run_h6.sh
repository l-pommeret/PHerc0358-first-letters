#!/bin/bash
# run_h6.sh : reader passes of the edge-of-hole test (keep/H6_stack.npy, 25 planes): Reader V3 at 0, -2, +2, rotated input, reversed order ; tube384 and u3d256
S=/people/pommeret/vesuvius/agents/fable0358_x5b/scripts; cd /dev/shm/pommeret_fable0358_x5b
G="$S/gpu_infer.sh keep/H6_stack.npy maps H6 --centre 12"
$G --models rv3 --faces reverse,forward --offsets 0
$G --models rv3 --faces reverse --offsets=-2,2
$G --models rv3 --faces reverse --rot90
$G --models tube,u3d --faces reverse
echo RUN_H6_DONE
