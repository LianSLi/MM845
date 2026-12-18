#!/usr/bin/env bash
# Reproduce the central results. usage: bash scripts/reproduce.sh [quick|full] [jobs]
#   quick (~3 min): tests, 3 seeds of the paired comparison, 3 scrambles of the 100-tet benchmark -> results/quick/
#                   (nothing else is touched)
#   full  (~40 min with 4 parallel jobs): everything in the report from the shipped checkpoints, then the PDF.
#         To retrain the v3 agents first (~20-30 min with six parallel runs on 4 cores): bash scripts/train_v3_all.sh && python scripts/select_v3.py
#   jobs: number of parallel worker processes for the evaluations (default 4)
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1      # sklearn MLPs on small batches are fastest single-threaded
MODE=${1:-quick}
J=${2:-4}
PY=${PYTHON:-python}
$PY scripts/check_setup.py
$PY tests/test_env.py

par() {   # par <n> <command...>: run the command n times with --shard i/n, in parallel
  local n=$1; shift
  for i in $(seq 0 $((n - 1))); do "$@" --shard "$i/$n" & done
  wait
}

if [ "$MODE" = quick ]; then
  OUT=results/quick; mkdir -p "$OUT"
  for mode in synth real; do
    par "$J" $PY scripts/evaluate_paired.py $mode --seeds 3 --out "$OUT/paired_$mode.jsonl"
    $PY scripts/evaluate_paired.py $mode --merge --out "$OUT/paired_$mode.jsonl"
  done
  $PY scripts/summarize_paired.py "$OUT"
  $PY scripts/large_scale.py compete --scrambles 3 --budgets 180 --manifolds "4_1(5,1)" \
      --methods rl_v3p_ens rl_v3_ens rl_v2 greedy_look greedy_bal greedy --out "$OUT/large_compete.jsonl"
  $PY scripts/large_scale.py summary --out "$OUT/large_compete.jsonl"
  echo "quick run finished; raw trials and summaries are in $OUT/ (the central results in results/ are untouched)"
else
  [ -f configs/instances.json ] || $PY scripts/make_instances.py --restarts 200 --pool 20
  [ -f checkpoints/v3/selection.json ] || $PY scripts/select_v3.py
  for mode in synth real; do
    par "$J" $PY scripts/evaluate_paired.py $mode --seeds 50
    $PY scripts/evaluate_paired.py $mode --merge
  done
  $PY scripts/summarize_paired.py
  $PY scripts/summarize_paired.py results/original     # the original study, for the before/after table
  $PY scripts/training_stats.py
  par "$J" $PY scripts/large_scale.py compete --scrambles 15
  $PY scripts/large_scale.py summary
  $PY scripts/make_figures.py
  $PY scripts/make_tables.py
  if command -v pdflatex >/dev/null; then
    (cd report && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null \
      && echo "report/main.pdf rebuilt")
  elif command -v tectonic >/dev/null; then
    (cd report && tectonic -X compile main.tex >/dev/null && echo "report/main.pdf rebuilt (tectonic)")
  else
    echo "no pdflatex or tectonic on PATH: tables and figures are in report/; compile report/main.tex yourself"
  fi
fi
