#!/bin/bash
#SBATCH --account=kempner_ydu_lab
#SBATCH --gres=gpu:1 --cpus-per-task=8 --mem=64G -t 1:00:00
#SBATCH -o /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon/logs/%x_%j.out
# kfseg_job.sbatch <names (kf_p_X_pred)...> : ann.json already updated -> SAM 3, objects, completion, video, silhouettes
scancel --name=$SLURM_JOB_NAME --state=PENDING 2>/dev/null
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
export PYTHONNOUSERSITE=1 HF_HOME=/n/netscratch/ydu_lab/Lab/akiruga HF_HUB_OFFLINE=1
P=/n/lab_storage/ydu_lab/akiruga/.conda/envs/test2/bin/python
L=logs/kfseg_$$.txt; : > $L
for e in "$@"; do rm -f real/v2/$e/sam3.npz; echo real/v2/$e >> $L; done
$P seg_sam3.py --many $L 2>&1 | grep -E "^prompt"
FORCE_OBJ=1 bash kf_redo.sh "$@"
