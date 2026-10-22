"""Run several analyze_safe variants (transfer and generator ablations) in one process.
Each line of the jobs file is the argument list of one analyze_safe call; its report goes to
results/<tag>/report_lr_<variant>.txt and its csv files are written by analyze_safe as usual.

    python -m experiments.batch_variants configs/analysis/variants_eegnet_0.txt
"""
import contextlib
import re
import shlex
import sys
import time

from experiments import analyze_safe
from safebci import config

for line in open(sys.argv[1], encoding="utf-8").read().splitlines():
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    args = shlex.split(line)
    tag = args[args.index("--tag") + 1]
    rest = [a for i, a in enumerate(args) if a != "--tag" and (i == 0 or args[i - 1] != "--tag")]
    variant = re.sub(r"[^A-Za-z0-9]+", "_", " ".join(rest)).strip("_")
    t0 = time.time()
    sys.argv = ["analyze_safe.py", *args]
    with open(config.RESULTS / tag / f"report_lr_{variant}.txt", "w") as f, contextlib.redirect_stdout(f):
        analyze_safe.main()
    print(f"done {tag} {variant} ({time.time() - t0:.0f}s)", flush=True)
