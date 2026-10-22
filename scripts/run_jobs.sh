#!/bin/bash
# Run experiment jobs in parallel (default module: experiments.run_safe; set MODULE to change it,
# e.g. MODULE=experiments.fullfit_accuracy).
#   usage: [MODULE=experiments.<name>] bash scripts/run_jobs.sh <jobs.txt> <n_parallel>
# Each line of jobs.txt holds the full argument list of one call and must end with --tag <tag>
# (LF or CRLF line endings both work). Logs go to $RESULTS/logs/<tag>.log; finished jobs are appended to
# $RESULTS/logs/_done.txt as "<tag> exit=<code>".
#   setsid nohup bash scripts/run_jobs.sh /abs/path/jobs.txt 6 > run.out 2>&1 < /dev/null &
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="${SAFEBCI_ROOT:-$HOME/work/safebci}/results"
PY="${PYTHON:-$HOME/anaconda3/bin/python}"
mkdir -p "$RESULTS/logs"
MODULE="${MODULE:-experiments.run_safe}"
export PYTHONUNBUFFERED=1 REPO RESULTS PY MODULE
cd "$REPO"
tr -d '\r' < "$1" | grep -v '^\s*$' | xargs -P "$2" -I{} bash -c 'a="{}"; t=$(echo "$a" | sed "s/.*--tag //; s/ .*//"); "$PY" -m "$MODULE" $a > "$RESULTS/logs/$t.log" 2>&1; echo "$t exit=$?" >> "$RESULTS/logs/_done.txt"'
