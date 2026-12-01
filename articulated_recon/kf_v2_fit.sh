#!/bin/bash
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
export PYTHONNOUSERSITE=1 HF_HOME=/n/netscratch/ydu_lab/Lab/akiruga HF_HUB_OFFLINE=1
P=/n/lab_storage/ydu_lab/akiruga/.conda/envs/test2/bin/python
for e in "$@"; do ( $P real_v2.py $e --no_recal $KFTAG > logs/kfv2_$e$KFTAGN.log 2>&1; echo "$e $(grep -E "robot:" logs/kfv2_$e$KFTAGN.log | tail -1)" ) & done
wait; echo FITDONE
