#!/usr/bin/env bash
# Train the v3 agents used in the report, in parallel (one CPU core each; ~20-30 minutes when six run at once
# on a 4-core machine):
#   v3_seed{0,1,2}        learned from scratch (prior_w = 0)
#   v3_prior_seed{0,1,2}  residual Q-learning on top of the look-ahead score (prior_w = 1)
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=${PYTHON:-python}
mkdir -p checkpoints/v3 results/logs
for s in 0 1 2; do
  $PY scripts/train_v3.py --out checkpoints/v3/v3_seed$s.pkl --seed $s > results/logs/train_v3_seed$s.log 2>&1 &
  $PY scripts/train_v3.py --out checkpoints/v3/v3_prior_seed$s.pkl --seed $s --set prior_w=1.0 tabu=1.0 \
      > results/logs/train_v3_prior_seed$s.log 2>&1 &
done
wait
echo "all v3 training runs finished"
# Ablation in the report's appendix (validation only; its curves are kept in results/val_logs.json):
#   for s in 0 1 2; do $PY scripts/train_v3.py --out checkpoints/v3/v3_nobonus_seed$s.pkl --seed $s \
#       --set success_bonus=0.0 terminate_at_target=False & done; wait
