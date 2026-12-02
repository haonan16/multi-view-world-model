#!/bin/bash
# after the real gripper bodies: ceiling check, then refit UR5 + Flexiv, complete, render, silhouette check
scancel --name=kf_grip --state=PENDING 2>/dev/null   # whichever copy starts first cancels the queued one
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
export PYTHONNOUSERSITE=1 HF_HOME=/n/netscratch/ydu_lab/Lab/akiruga HF_HUB_OFFLINE=1
P=/n/lab_storage/ydu_lab/akiruga/.conda/envs/test2/bin/python
$P kf_silgt.py kf_strict_rh20t_2_gt kf_rh20t_0_gt kf_rh20t_15_gt kf_rh20t_3_gt 2>&1 | grep -E "^kf_"
export SIL_SELECT=1.0 FRAME_RESTARTS=24 OWN_ROBOT=1 KFTAG="--tag _s1.0r24" KFTAGN=_s1.0r24
./kf_v2_fit.sh $(sed -n 1,8p logs/kf_nonfranka.txt)
./kf_v2_fit.sh $(sed -n 9,16p logs/kf_nonfranka.txt)
$P kf_complete.py $(sed 's/$/_s1.0r24/' logs/kf_nonfranka.txt) 2>&1 | grep -v "only got" | cut -c1-160
FIT=fit_complete.pkl TAG=_s1.0r24 $P render3d_interp.py logs/kf_nonfranka.txt 2>&1 | grep -cE "wrote"
$P kf_silcheck.py strict_rh20t_5 rh20t_9 strict_rh20t_2 rh20t_0 strict_rh20t_1 strict_rh20t_3 strict_rh20t_4 rh20t_3 rh20t_6 rh20t_15 2>&1 | grep -E "^kf_"
echo GRIPDONE
