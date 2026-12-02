#!/bin/bash
#SBATCH -p gpu_requeue
#SBATCH --constraint="a100|h100|h200" --gres=gpu:1 --cpus-per-task=16 --mem=96G -t 2:00:00
#SBATCH -J kf_kuka
#SBATCH -o /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon/logs/kf_kuka_%j.out
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
scancel --name=kf_kuka --state=PENDING 2>/dev/null
export PYTHONNOUSERSITE=1 HF_HOME=/n/netscratch/ydu_lab/Lab/akiruga HF_HUB_OFFLINE=1
P=/n/lab_storage/ydu_lab/akiruga/.conda/envs/test2/bin/python
$P kf_to_v2.py rh20t_12 pred rh20t_12 gt && $P kf_gtq.py kf_rh20t_12_pred kf_rh20t_12_gt
rm -f real/v2/kf_rh20t_12_*/sam3.npz; printf "real/v2/kf_rh20t_12_pred\nreal/v2/kf_rh20t_12_gt\n" > logs/kf_kuka.txt
$P seg_sam3.py --many logs/kf_kuka.txt 2>&1 | grep prompt
export SIL_SELECT=1.0 FRAME_RESTARTS=24 OWN_ROBOT=1 KFTAG="--tag _s1.0r24" KFTAGN=_s1.0r24
./kf_v2_fit.sh kf_rh20t_12_pred kf_rh20t_12_gt
$P kf_complete.py kf_rh20t_12_pred_s1.0r24 kf_rh20t_12_gt_s1.0r24 2>&1 | grep -v "only got" | cut -c1-300
printf "kf_rh20t_12_pred\nkf_rh20t_12_gt\n" > logs/kf_kuka_n.txt
FIT=fit_complete.pkl TAG=_s1.0r24 $P render3d_interp.py logs/kf_kuka_n.txt 2>&1 | grep -E "wrote|Error"
$P kf_silcheck.py rh20t_12 2>&1 | grep -E "^kf_"
CABLE= $P kf_silgt.py kf_rh20t_12_gt 2>&1 | grep -E "^kf_"
echo KUKADONE
