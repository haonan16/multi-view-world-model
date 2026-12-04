#!/bin/bash
#SBATCH --account=kempner_ydu_lab
#SBATCH --constraint="a100|h100|h200"
#SBATCH --gres=gpu:1 --cpus-per-task=16 --mem=128G -t 1:30:00
#SBATCH -o /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon/logs/%x_%j.out
# kfr_job.sbatch <names (kf_p_X_pred)...> : completion + video + silhouette check on its own GPU
scancel --name=$SLURM_JOB_NAME --state=PENDING 2>/dev/null
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
bash kf_redo.sh "$@"
