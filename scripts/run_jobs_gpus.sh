#!/bin/bash
# Multi-GPU variant of run_jobs.sh: jobs are dealt round-robin to <n_gpus> lanes; lane g runs its jobs with
# CUDA_VISIBLE_DEVICES=g, <per_gpu> at a time, each limited to <threads> CPU threads.
#   usage: [MODULE=experiments.<name>] bash scripts/run_jobs_gpus.sh <jobs.txt> <n_gpus> <per_gpu> [threads]
#   setsid nohup bash scripts/run_jobs_gpus.sh /abs/path/jobs.txt 6 2 4 > run.out 2>&1 < /dev/null &
# Logs: $RESULTS/logs/<tag>.log; finished jobs are appended to $RESULTS/logs/_done.txt as "<tag> exit=<code>".
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="${SAFEBCI_ROOT:-$HOME/work/safebci}/results"
PY="${PYTHON:-$HOME/anaconda3/bin/python}"
MODULE="${MODULE:-experiments.run_safe}"
NG="$2"; PER="$3"; TH="${4:-4}"
mkdir -p "$RESULTS/logs"
export PYTHONUNBUFFERED=1 REPO RESULTS PY MODULE OMP_NUM_THREADS="$TH" MKL_NUM_THREADS="$TH" OPENBLAS_NUM_THREADS="$TH"
cd "$REPO"
for g in $(seq 0 $((NG - 1))); do
  tr -d '\r' < "$1" | grep -v '^\s*$' | awk -v n="$NG" -v g="$g" '(NR - 1) % n == g' |
    CUDA_VISIBLE_DEVICES=$g xargs -P "$PER" -I{} bash -c 'a="{}"; t=$(echo "$a" | sed "s/.*--tag //; s/ .*//"); "$PY" -m "$MODULE" $a > "$RESULTS/logs/$t.log" 2>&1; echo "$t exit=$?" >> "$RESULTS/logs/_done.txt"' &
done
wait
