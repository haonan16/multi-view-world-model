#!/bin/bash
#SBATCH -p gpu_requeue
#SBATCH --constraint="a100|h100|h200" --gres=gpu:1 --cpus-per-task=8 --mem=96G -t 1:00:00
#SBATCH -J kf_infill
#SBATCH -o /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon/logs/kf_infill_%j.out
cd /n/lab_storage/ydu_lab/Lab/akiruga/ego_world_model/ego_world_model_clean
module load cuda/12.4.1-fasrc01 2>/dev/null || true
ENV_TAR=/n/netscratch/ydu_lab/Lab/akiruga/envs/test2.tar.zst
LOCAL_ENV=/tmp/${USER}_envs/test2
[ -x $LOCAL_ENV/bin/python ] || { mkdir -p /tmp/${USER}_envs && zstd -dc $ENV_TAR | tar -C /tmp/${USER}_envs -xf - ; }
export PATH=$LOCAL_ENV/bin:$PATH HF_HOME=/n/netscratch/ydu_lab/Lab/akiruga HF_HUB_OFFLINE=1 PYTHONPATH=$PWD PYTHONNOUSERSITE=1
K=/n/netscratch/ydu_lab/Lab/akiruga/kf_runs/qual_kf_mix_14500/export
python /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon/kf_infill.py $K/rh20t_9 rh20t 9 /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon/results/kf13/rh20t_9
