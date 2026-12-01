#!/bin/bash
# kf_gpu.sh <export sample dirs...> : prep + DA3 + SAM 3 for pred and gt
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
export PYTHONNOUSERSITE=1 HF_HOME=/n/netscratch/ydu_lab/Lab/akiruga HF_HUB_OFFLINE=1
PY=/n/lab_storage/ydu_lab/akiruga/.conda/envs/test2/bin/python
$PY kf_prep.py "$@"
L=logs/kf_sam_$$.txt; : > $L
for d in "$@"; do n=${KF_PREFIX}$(basename $d); for s in pred gt; do [ -f results/kf/${n}_$s/sam3.npz ] || echo results/kf/${n}_$s >> $L; done; done
[ -s $L ] && $PY seg_sam3.py --many $L
echo KFGPU_DONE
