#!/bin/bash
# run_m13_rest.sh : the reader passes of run_m13.sh that could not run while other users filled the GPU memory (the slabs are already rendered; infer_stack.py skips existing maps).
# Each pass is repeated until it ends without error (up to 60 attempts, 40 s apart): another user's job can take the memory between the check of gpu_infer.sh and the allocation.
# Small windows: Reader V3 and tube384 peak at 1.5 GiB (let through with 2300 MiB free); u3d256 and TRACE wait for 4500 MiB.
S=/people/pommeret/vesuvius/agents/fable0358_x5b/scripts; B=/dev/shm/pommeret_fable0358_x5b; cd $B/x5c
try() { for i in $(seq 1 60); do if "$@"; then return 0; fi; echo "RETRY $i $(date +%H:%M:%S)"; sleep 40; done; echo "GAVE_UP $*"; return 1; }
export GPU_NEED_MIB=2300
G="$S/gpu_infer.sh keep/M13_slab.npy maps M13 --centre 40"
try $G --models rv3 --faces forward --offsets=-8,-4,0,4,8
try $G --models rv3 --faces reverse --shuffle --offsets=-4,0,4
G="$S/gpu_infer.sh keep/VC25_stack.npy maps VC25 --centre 12"
try $G --models rv3 --faces reverse --offsets=0,-2,2,-4,4
try $G --models rv3 --faces reverse --rot90 --offsets=0
try $G --models rv3 --faces forward --offsets=0
try $G --models rv3 --faces reverse --shuffle --offsets=0
G="$S/gpu_infer.sh keep/M13b_slab.npy maps M13b --centre 40"
try $G --models rv3 --faces reverse --offsets=-16,-14,-12,-10,-8,-6,-4,-2,0,2,4,6,8,10,12,14,16
try $G --models rv3 --faces forward --offsets=-12,0,12
try $S/gpu_infer.sh keep/M13_slab.npy maps M13 --centre 40 --models tube --faces reverse,forward --offsets=0
echo RV3_TUBE_DONE
export GPU_NEED_MIB=4500
try $S/gpu_infer.sh keep/M13_slab.npy maps M13 --centre 40 --models u3d,trace --faces reverse,forward --offsets=0
echo RUN_M13_REST_DONE
