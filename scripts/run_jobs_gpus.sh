#!/bin/bash
# Multi-GPU variant of run_jobs.sh: jobs are dealt round-robin to <n_gpus> lanes; lane g runs its jobs with
# its allocated CUDA_VISIBLE_DEVICES entry, <per_gpu> at a time, each limited to <threads> CPU threads.
#   usage: [MODULE=experiments.<name>] bash scripts/run_jobs_gpus.sh <jobs.txt> <n_gpus> <per_gpu> [threads]
# Run inside a Slurm allocation, e.g. srun -p <gpu_partition> --gpus=2 bash scripts/run_jobs_gpus.sh <jobs.txt> 2 1 4.
# Logs: $RESULTS/logs/<tag>.log; finished jobs are appended to $RESULTS/logs/_done.txt as "<tag> exit=<code>".
set -u
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Run this launcher inside a Slurm allocation with srun or sbatch." >&2
  exit 1
fi
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$HOME/anaconda3/bin/python}"
MODULE="${MODULE:-experiments.run_safe}"
NG="$2"; PER="$3"; TH="${4:-4}"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "No allocated CUDA_VISIBLE_DEVICES list is available." >&2
  exit 1
fi
IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
if (( NG > ${#GPU_IDS[@]} )); then
  echo "Requested GPU lanes exceed the allocated CUDA_VISIBLE_DEVICES list." >&2
  exit 1
fi
cd "$REPO" || exit
RESULTS="$("$PY" -m safebci.config --results-root)" || exit $?
mkdir -p "$RESULTS/logs"
export PYTHONUNBUFFERED=1 REPO RESULTS PY MODULE OMP_NUM_THREADS="$TH" MKL_NUM_THREADS="$TH" OPENBLAS_NUM_THREADS="$TH"
for g in $(seq 0 $((NG - 1))); do
  tr -d '\r' < "$1" | grep -v '^\s*$' | awk -v n="$NG" -v g="$g" '(NR - 1) % n == g' |
    CUDA_VISIBLE_DEVICES="${GPU_IDS[$g]}" xargs -P "$PER" -I{} bash -c 'a="{}"; t=$(echo "$a" | sed "s/.*--tag //; s/ .*//"); "$PY" -m "$MODULE" $a > "$RESULTS/logs/$t.log" 2>&1; echo "$t exit=$?" >> "$RESULTS/logs/_done.txt"' &
done
wait
