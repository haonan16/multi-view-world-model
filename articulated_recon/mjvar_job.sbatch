#!/bin/bash
#SBATCH -p shared --account=ydu_lab -c 32 --mem=96G -t 2:00:00
#SBATCH -o /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon/logs/%x_%j.out
# mjvar_job.sbatch <task file>: each line "VAR=x KEY=val ... <scene>" -> mj_robot.py variant run, 32 in parallel
scancel --name=$SLURM_JOB_NAME --state=PENDING 2>/dev/null
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
export PYTHONNOUSERSITE=1 PYTHONPATH=$PWD/tools/mj MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
one() { set -- $1; n=${@: -1}; [ -f results/mujoco/variants/${n}__${1#VAR=}.json ] && return; env ${@:1:$#-1} /n/lab_storage/ydu_lab/akiruga/.conda/envs/test2/bin/python mj_robot.py $n > logs/mjv_${n}_${1#VAR=}.log 2>&1; echo "done $1 $n"; }
export -f one
cat "$1" | xargs -P 32 -I{} bash -c 'one "{}"'
echo ALLDONE
