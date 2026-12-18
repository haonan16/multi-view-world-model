#!/bin/bash
#SBATCH --account=kempner_ydu_lab
#SBATCH --gres=gpu:1 --cpus-per-task=8 --mem=64G -t 1:00:00
#SBATCH -o /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon/logs/%x_%j.out
# kfrp_job.sbatch <names (p_X)...> : re-prompted annotation -> SAM 3, objects, completion, video, silhouettes
scancel --name=$SLURM_JOB_NAME --state=PENDING 2>/dev/null
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
bash kf_reprompt.sh "$@"
