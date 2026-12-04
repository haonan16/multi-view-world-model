#!/bin/bash
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
export PYTHONNOUSERSITE=1 HF_HOME=/n/netscratch/ydu_lab/Lab/akiruga HF_HUB_OFFLINE=1
/n/lab_storage/ydu_lab/akiruga/.conda/envs/test2/bin/python seg_sam3.py --many logs/kfr_drawer.txt 2>&1 | grep -E "prompt 'white"
FORCE_OBJ=1 ./kf_redo.sh kf_p_rh20t_human_21_pred kf_p_rh20t_human_29_pred
