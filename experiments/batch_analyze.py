"""Run analyze_safe for several tags in one process, reusing the imported analysis modules.

    python -m experiments.batch_analyze f_eegnet_2a f_eegnet_2b ...
"""
import contextlib
import sys

from experiments import analyze_safe
from safebci import config

for tag in sys.argv[1:]:
    sys.argv = ["analyze_safe.py", "--tag", tag]
    with open(config.RESULTS / tag / "report_lr.txt", "w") as f, contextlib.redirect_stdout(f):
        analyze_safe.main()
    print("done", tag, flush=True)
