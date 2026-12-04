#!/bin/bash
# score pool predictions as they land (until both pool jobs are gone and everything is scored)
cd /n/lab_storage/ydu_lab/Lab/akiruga/articulated_recon
export PYTHONNOUSERSITE=1 HF_HOME=/n/netscratch/ydu_lab/Lab/akiruga HF_HUB_OFFLINE=1
P=/n/lab_storage/ydu_lab/akiruga/.conda/envs/test2/bin/python
K=/n/netscratch/ydu_lab/Lab/akiruga/kf_runs/pool
for i in $(seq 1 40); do
  $P pool_judge.py $K/rh20t/export --out results/pool_judge_robot.json
  $P pool_judge.py $K/rh20t_human/export --out results/pool_judge_human.json
  squeue -u akiruga -h -o "%j" | grep -q pool_ || break
  sleep 120
done
echo JUDGEDONE
