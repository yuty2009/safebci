#!/bin/bash
# Run experiment jobs in parallel (default module: experiments.run_safe; set MODULE to change it,
# e.g. MODULE=experiments.fullfit_accuracy).
#   usage: [MODULE=experiments.<name>] bash scripts/run_jobs.sh <jobs.txt> <n_parallel>
# Each line of jobs.txt holds the full argument list of one call and must end with --tag <tag>
# (LF or CRLF line endings both work). Logs go to $RESULTS/logs/<tag>.log; finished jobs are appended to
# $RESULTS/logs/_done.txt as "<tag> exit=<code>".
# Run inside a Slurm allocation, e.g. srun -p <gpu_partition> --gpus=1 bash scripts/run_jobs.sh <jobs.txt> 1.
set -u
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Run this launcher inside a Slurm allocation with srun or sbatch." >&2
  exit 1
fi
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$HOME/anaconda3/bin/python}"
MODULE="${MODULE:-experiments.run_safe}"
cd "$REPO" || exit
RESULTS="$("$PY" -m safebci.config --results-root)" || exit $?
mkdir -p "$RESULTS/logs"
export PYTHONUNBUFFERED=1 REPO RESULTS PY MODULE
tr -d '\r' < "$1" | grep -v '^\s*$' | xargs -P "$2" -I{} bash -c 'a="{}"; t=$(echo "$a" | sed "s/.*--tag //; s/ .*//"); "$PY" -m "$MODULE" $a > "$RESULTS/logs/$t.log" 2>&1; echo "$t exit=$?" >> "$RESULTS/logs/_done.txt"'
