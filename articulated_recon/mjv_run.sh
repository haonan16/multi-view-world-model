#!/bin/bash
# mjv_run.sh <name> <variant|default> [ENV=VAL ...] : one MuJoCo run of a MANO human scene
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
n=$1; v=$2; shift 2; [ "$v" = default ] && V="" || V=$v
env PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MUJOCO_GL=osmesa VARIANT=$V "$@" /n/lab_storage/ydu_lab/akiruga/.conda/envs/roboprog/bin/python mj_mano.py $n > logs/mjv_${n}__$v.log 2>&1
