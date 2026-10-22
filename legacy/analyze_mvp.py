"""Metrics for uncertainty-aware rejection, computed from the npz files written by legacy/run_mvp.py.

For each (subject, seed, family) the abstention threshold is calibrated on the *clean validation split* (session T)
to a target coverage (default 90 %), then frozen and applied to every test condition (session E):
  acc        accuracy without rejection
  cov        fraction of trials on which a command is issued
  sel_acc    accuracy on issued commands
  wcr        wrong-command rate = issued AND wrong / all trials   (the safety-relevant number)
  aurc       area under the risk-coverage curve (threshold-free, lower is better)
Scores: 'msp' = 1 - max predictive prob (all families); 'mi' = mutual information (stochastic families only).

    python -m legacy.analyze_mvp --tag mvp [--score msp] [--target_cov 0.9]
"""
import argparse
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from safebci import config
from safebci.monitor.metrics import auroc, aurc


def unc(rec, cond, score):
    p = rec[f"{cond}/probs"]
    return 1 - p.max(1) if score == "msp" else rec[f"{cond}/mi"]





def evaluate(path, score, target_cov):
    rec = dict(np.load(path))
    conds = sorted({k.split("/")[0] for k in rec if k.endswith("/probs")} - {"val"})
    tau = np.quantile(unc(rec, "val", score), target_cov)
    y = rec["y_test"]
    rows = []
    u_clean = unc(rec, "clean", score)
    for c in conds:
        u = unc(rec, c, score)
        correct = rec[f"{c}/probs"].argmax(1) == y
        acc_mask = u <= tau
        rows.append(dict(cond=c, acc=correct.mean(), cov=acc_mask.mean(),
                         sel_acc=correct[acc_mask].mean() if acc_mask.any() else np.nan,
                         wcr=(acc_mask & ~correct).mean(), aurc=aurc(u, correct),
                         det_auroc=np.nan if c == "clean" else auroc(u, u_clean)))
    # expert-flagged artifact trials in session E (real, not simulated)
    art = rec["art_test"].astype(bool)
    extra = {}
    if 0 < art.sum() < len(art):
        extra = dict(art_auroc=auroc(u_clean[art], u_clean[~art]),
                     art_acc=(rec["clean/probs"].argmax(1) == y)[art].mean())
    return rows, extra


def cond_order(c):
    m = re.match(r"([a-z]+)_?([-\d.]*)", c)
    fam_rank = ["clean", "eog", "emg", "square", "npp", "mains", "pop", "drop", "pgd", "adapt"]
    fam = m.group(1)
    lvl = float(m.group(2)) if m.group(2) not in ("", "-") else 0
    return (fam_rank.index(fam) if fam in fam_rank else 99, -lvl if fam in ("eog", "emg") else lvl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="mvp")
    ap.add_argument("--score", default="msp", choices=["msp", "mi"])
    ap.add_argument("--target_cov", type=float, default=0.9)
    args = ap.parse_args()

    rows, extras = [], defaultdict(list)
    for f in sorted((config.RESULTS / args.tag).glob("s*_seed*_*.npz")):
        subj, seed, arch, fam = re.match(r"s(\d+)_seed(\d+)_(\w+?)_(\w+)\.npz", f.name).groups()
        if args.score == "mi" and fam in ("det", "bnn_mean"):
            continue
        r, ex = evaluate(f, args.score, args.target_cov)
        for row in r:
            rows.append(dict(subj=int(subj), seed=int(seed), arch=arch, fam=fam, **row))
        if ex:
            extras[fam].append(ex)

    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS / args.tag / f"metrics_{args.score}_cov{args.target_cov}.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500)
    fams = [f for f in ["det", "mcd", "ens", "bnn", "bnn_mean"] if f in df.fam.unique()]
    conds = sorted(df.cond.unique(), key=cond_order)
    for metric in ["acc", "wcr", "cov", "aurc", "det_auroc"]:
        t = df.groupby(["cond", "fam"])[metric].mean().unstack()[fams].reindex(conds)
        print(f"\n=== {metric}  (score={args.score}, target coverage on clean val={args.target_cov}; "
              f"mean over {df.subj.nunique()} subjects x {df.seed.nunique()} seeds)")
        print((t * 100).round(1).to_string())
    print("\n=== expert-flagged artifact trials in session E (clean condition)")
    for fam, ex in extras.items():
        e = pd.DataFrame(ex).mean()
        print(f"{fam:8s} AUROC(unc flags artifact)={e.art_auroc:.3f}  acc on flagged trials={e.art_acc:.3f}")


if __name__ == "__main__":
    main()
