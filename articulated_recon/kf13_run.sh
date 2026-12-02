#!/bin/bash
#SBATCH -p gpu_requeue
#SBATCH --constraint="a100|h100|h200" --gres=gpu:1 --cpus-per-task=16 --mem=96G -t 2:00:00
#SBATCH -J kf13
#SBATCH -o /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon/logs/kf13_%j.out
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
export PYTHONNOUSERSITE=1 HF_HOME=/n/netscratch/ydu_lab/Lab/akiruga HF_HUB_OFFLINE=1
P=/n/lab_storage/ydu_lab/akiruga/.conda/envs/test2/bin/python
$P kf_prep.py results/kf13/rh20t_9k13 2>&1 | grep -E "prepared|^da3"
$P kf_to_v2.py rh20t_9k13 pred && $P kf_gtq.py kf_rh20t_9k13_pred
echo real/v2/kf_rh20t_9k13_pred > logs/kf13.txt
$P seg_sam3.py --many logs/kf13.txt 2>&1 | grep prompt
export SIL_SELECT=1.0 FRAME_RESTARTS=24 OWN_ROBOT=1 KFTAG="--tag _s1.0r24" KFTAGN=_s1.0r24
./kf_v2_fit.sh kf_rh20t_9k13_pred
$P kf_complete.py kf_rh20t_9k13_pred_s1.0r24 2>&1 | grep -v "only got" | cut -c1-300
echo kf_rh20t_9k13_pred > logs/kf13n.txt
FIT=fit_complete.pkl TAG=_s1.0r24 $P render3d_interp.py logs/kf13n.txt 6 2>&1 | grep -E "wrote|Error"
$P kf_silcheck.py rh20t_9k13 2>&1 | grep -E "^kf_"
echo K13DONE
