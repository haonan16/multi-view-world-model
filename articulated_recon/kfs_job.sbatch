#!/bin/bash
#SBATCH --account=kempner_ydu_lab
#SBATCH --gres=gpu:1 --cpus-per-task=4 --mem=48G -t 0:30:00
#SBATCH -o /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon/logs/%x_%j.out
# kfs_job.sbatch <names (p_X)...> : silhouette check only
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
PYTHONNOUSERSITE=1 /n/lab_storage/ydu_lab/akiruga/.conda/envs/test2/bin/python kf_silcheck.py "$@" 2>&1 | grep -E "^kf_"
echo SILDONE
