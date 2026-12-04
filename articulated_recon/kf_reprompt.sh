#!/bin/bash
# agent refinement round 2: new target prompts (annotation already updated) -> re-convert, SAM 3, objects, completion,
# video, silhouettes.   kf_reprompt.sh <names (p_X)...>
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
export PYTHONNOUSERSITE=1 HF_HOME=/n/netscratch/ydu_lab/Lab/akiruga HF_HUB_OFFLINE=1
P=/n/lab_storage/ydu_lab/akiruga/.conda/envs/test2/bin/python
L=logs/kfrp_$$.txt; : > $L; E_=""
for n in "$@"; do
  if echo $n | grep -q human; then $P kf_to_v2.py --nocal $n pred > /dev/null; else $P kf_to_v2.py $n pred > /dev/null; $P kf_gtq.py kf_${n}_pred > /dev/null 2>&1; fi
  rm -f real/v2/kf_${n}_pred/sam3.npz; echo real/v2/kf_${n}_pred >> $L; E_="$E_ kf_${n}_pred"
done
$P seg_sam3.py --many $L 2>&1 | grep -E "^prompt" | grep -v "robot arm\|'hand'"
FORCE_OBJ=1 ./kf_redo.sh $E_
