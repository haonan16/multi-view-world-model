#!/bin/bash
# Planner prediction -> 3D action, batch of picked pool samples (agent annotations already in results/kf/annotation.json
# under the key p_<sample>).   kf_batch.sh <pool source dir (export parent)> <sample names...>
# Steps: DA3 (one load) -> calibrated conversion -> SAM 3 with the annotation prompts (one load) -> robot / hand fit
# (parallel, silhouette-selected, per-keyframe restarts) -> completion (task fulfilled, minimal change) -> 3-row video
# with joint-space interpolation -> silhouette agreement.  ~3 min per sample of optimisation, run 4 at a time.
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
export PYTHONNOUSERSITE=1 HF_HOME=/n/netscratch/ydu_lab/Lab/akiruga HF_HUB_OFFLINE=1
P=/n/lab_storage/ydu_lab/akiruga/.conda/envs/test2/bin/python
SRC=$1; shift
D=""; for n in "$@"; do D="$D $SRC/export/$n"; done
KF_SRCS=pred KF_PREFIX=p_ $P kf_prep.py $D 2>&1 | grep -E "prepared|^da3" | tail -2
: > logs/kfb_sam_$$.txt; NAMES=""
for n in "$@"; do
  hum=$(echo $n | grep -c human)
  if [ $hum = 1 ]; then $P kf_to_v2.py --nocal p_$n pred > /dev/null; else $P kf_to_v2.py p_$n pred > /dev/null && $P kf_gtq.py kf_p_${n}_pred > /dev/null 2>&1; fi
  [ -f real/v2/kf_p_${n}_pred/sam3.npz ] || echo real/v2/kf_p_${n}_pred >> logs/kfb_sam_$$.txt
  NAMES="$NAMES kf_p_${n}_pred"
done
[ -s logs/kfb_sam_$$.txt ] && $P seg_sam3.py --many logs/kfb_sam_$$.txt 2>&1 | grep -c prompt
fit_one() {
  e=$1
  if echo $e | grep -q human; then
    FG_MASK=sam3.npz FG_PROMPT=hand SIL_SELECT=1.0 SIL_PROMPT=hand FRAME_RESTARTS=12 OWN_ROBOT=1 $P real_v2.py $e --no_recal --tag _s1.0r24 > logs/kfb_$e.log 2>&1
  else
    SIL_SELECT=1.0 FRAME_RESTARTS=12 OWN_ROBOT=1 $P real_v2.py $e --no_recal --tag _s1.0r24 > logs/kfb_$e.log 2>&1
  fi
  echo "$e $(grep -E 'robot:' logs/kfb_$e.log | tail -1 | cut -c1-80) $(grep -c Traceback logs/kfb_$e.log) tracebacks"
}
N=0
for e in $NAMES; do fit_one $e & N=$((N+1)); [ $((N % 4)) = 0 ] && wait; done; wait
$P kf_complete.py $(for e in $NAMES; do echo ${e}_s1.0r24; done) 2>&1 | grep -v "only got" | cut -c1-200
echo $NAMES | tr ' ' '\n' > logs/kfb_names_$$.txt
FIT=fit_complete.pkl TAG=_s1.0r24 $P render3d_interp.py logs/kfb_names_$$.txt 2>&1 | grep -cE "wrote"
$P kf_silcheck.py $(for e in $NAMES; do echo ${e#kf_} | sed 's/_pred$//'; done) 2>&1 | grep -E "^kf_"
echo BATCHDONE
