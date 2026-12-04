#!/bin/bash
#SBATCH -p gpu_requeue
#SBATCH --constraint="a100|h100|h200" --gres=gpu:1 --cpus-per-task=8 --mem=96G -t 8:00:00
#SBATCH -o /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon/logs/pool_%x_%j.out
# pool_gen.sbatch <source> <n> : predictions (text guidance 6) for n held-out episodes of a source, with exports
cd /n/lab_storage/ydu_lab/Lab/akiruga/ego_world_model/ego_world_model_clean
scancel --name=$SLURM_JOB_NAME --state=PENDING 2>/dev/null   # first copy to start wins
module load cuda/12.4.1-fasrc01 2>/dev/null || true
ENV_TAR=/n/netscratch/ydu_lab/Lab/akiruga/envs/test2.tar.zst
LOCAL_ENV=/tmp/${USER}_envs/test2
[ -x $LOCAL_ENV/bin/python ] || { mkdir -p /tmp/${USER}_envs && zstd -dc $ENV_TAR | tar -C /tmp/${USER}_envs -xf - ; }
export PATH=$LOCAL_ENV/bin:$PATH HF_HOME=/n/netscratch/ydu_lab/Lab/akiruga HF_HUB_OFFLINE=1 PYTHONPATH=$PWD NO_SWAP=1
python scripts/rh20t/qual_kf.py --ckpt /n/netscratch/ydu_lab/Lab/akiruga/kf_runs/final/kf_planner_step26000.ckpt \
  --out /n/netscratch/ydu_lab/Lab/akiruga/kf_runs/pool/$1 --sources $1:$2 --n_eval $2 --tg 6 --hg 1
