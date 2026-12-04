#!/bin/bash
# agent refinement round: re-run objects (keeps the body fit) for samples whose target / destination failed, then
# completion, video and silhouette check for every given sample.   kf_redo.sh <names (kf_p_X_pred)...>
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
export PYTHONNOUSERSITE=1 HF_HOME=/n/netscratch/ydu_lab/Lab/akiruga HF_HUB_OFFLINE=1
P=/n/lab_storage/ydu_lab/akiruga/.conda/envs/test2/bin/python
obj_one() {
  e=$1
  if grep -q "SKIPPED" logs/kfb_$e.log 2>/dev/null || [ -n "$FORCE_OBJ" ]; then
    if echo $e | grep -q human; then X="FG_MASK=sam3.npz FG_PROMPT=hand"; else X=""; fi
    env $X OWN_ROBOT=1 $P real_v2.py $e --no_recal --tag _s1.0r24 --stage objects > logs/kfr_$e.log 2>&1
    echo "$e objects: $(grep -cE 'SKIPPED' logs/kfr_$e.log) skipped"
  fi
}
N=0
for e in "$@"; do obj_one $e & N=$((N+1)); [ $((N % 6)) = 0 ] && wait; done; wait
$P kf_complete.py $(for e in "$@"; do echo ${e}_s1.0r24; done) 2>&1 | grep -v "only got" | cut -c1-160
L=logs/kfr_names_$$.txt; echo "$@" | tr ' ' '\n' > $L
FIT=fit_complete.pkl TAG=_s1.0r24 $P render3d_interp.py $L 2>&1 | grep -cE "wrote"
$P kf_silcheck.py $(for e in "$@"; do echo ${e#kf_} | sed 's/_pred$//'; done) 2>&1 | grep -E "^kf_"
echo REDODONE
