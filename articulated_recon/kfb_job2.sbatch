#!/bin/bash
#SBATCH -p kempner_requeue
#SBATCH --account=kempner_ydu_lab
#SBATCH --constraint="h100|h200"
#SBATCH --gres=gpu:1 --cpus-per-task=16 --mem=128G -t 3:00:00
#SBATCH -o /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon/logs/%x_%j.out
# kfb_job.sbatch <pool source dir> <names...> : one batch of the 3D pipeline on its own GPU
scancel --name=$SLURM_JOB_NAME --state=PENDING 2>/dev/null
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
./kf_batch2.sh "$@"
