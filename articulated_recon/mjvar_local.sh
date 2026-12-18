#!/bin/bash
# local runner for the same task file (reverse order, skips finished runs), 7 in parallel
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
export PYTHONNOUSERSITE=1 PYTHONPATH=$PWD/tools/mj MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
one() { set -- $1; n=${@: -1}; [ -f results/mujoco/variants/${n}__${1#VAR=}.json ] && return; env ${@:1:$#-1} /n/lab_storage/ydu_lab/akiruga/.conda/envs/test2/bin/python mj_robot.py $n > logs/mjv_${n}_${1#VAR=}.log 2>&1; echo "done $1 $n"; }
export -f one
tac "$1" | xargs -P 7 -I{} bash -c 'one "{}"'
echo ALLDONE
