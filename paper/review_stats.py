"""Statistics for the second review round (ISSUES.md, R1/R3/R4 and the MC-dropout check), from review_metrics.csv.

  - every comparison uses the subjects for which all compared rules reach the operating point (common subject set);
  - multiple retrospective operating points: selective risk at coverage 10-50 %, wrong-command rate at
    correct-command rates of 5-30 %;
  - mean PAE-minus-rule differences over the 21 settings with a cluster bootstrap over the 7 datasets (the three
    decoders of a dataset are resampled together);
  - deployable (frozen-threshold) coverage / WCR / CCR of PAE with and without the MC-dropout feature;
  - Brier skill of the PAE score for ensemble errors against a constant predictor (oracle test base rate, and the
    base rate of the training meta data).

    python scripts/review_stats.py [--aug]
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from _paths import config

warnings.filterwarnings("ignore")
DS = ["2a", "2b", "obmi", "bench", "mssvep", "won", "merp"]
ARCHS = ["eegnet", "shallow", "deep"]
OPS = ["risk@0.1", "risk@0.2", "risk@0.3", "risk@0.5", "wcr@ccr=0.05", "wcr@ccr=0.1", "wcr@ccr=0.2", "wcr@ccr=0.3",
       "aurc", "err_auroc", "cov@risk<=0.2"]
HIGHER = {"err_auroc", "cov@risk<=0.2"}


def load(tag):
    p = config.RESULTS / tag / "review_metrics.csv"
    return pd.read_csv(p) if p.exists() else None


def subj_table(d, metric, methods, cond="POOLED"):
    x = d[d.cond == cond].groupby(["subj", "method"])[metric].mean().unstack()[methods]
    return x.dropna() * 100                                     # common subject set


def cluster_ci(diff, ds, rng, B=5000):
    """Mean over settings; percentile CI from resampling datasets (all decoders of a dataset together)."""
    diff, ds = np.asarray(diff), np.asarray(ds)
    u = np.unique(ds)
    groups = [diff[ds == k] for k in u]
    b = [np.concatenate([groups[i] for i in rng.integers(0, len(u), len(u))]).mean() for _ in range(B)]
    return diff.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    sfx = "_aug" if args.aug else ""
    rows = []
    for arch in ARCHS:
        for ds in DS:
            d = load(f"f_{arch}_{ds}{sfx}")
            if d is None:
                continue
            for metric in OPS:
                for vs in ["ens_msp", "gate", "mon_noMC", "mon_pert", "mon_2s", "mon_clean"]:
                    x = subj_table(d, metric, ["mon_noDT", vs])
                    if len(x) < 6:
                        continue
                    dd = x.mon_noDT - x[vs]
                    sign = 1 if metric in HIGHER else -1
                    p = wilcoxon(dd).pvalue if (dd != 0).any() else 1.0
                    rows.append(dict(arch=arch, ds=ds, metric=metric, vs=vs, n=len(x), pae=x.mon_noDT.mean(),
                                     other=x[vs].mean(), diff=dd.mean(), p=p, better=sign * dd.mean() > 0,
                                     sig_better=(sign * dd.mean() > 0) & (p < 0.05),
                                     sig_worse=(sign * dd.mean() < 0) & (p < 0.05)))
    r = pd.DataFrame(rows)
    r.to_csv(config.RESULTS / f"review_stats{sfx}.csv", index=False)
    pd.set_option("display.width", 250)
    print("== retrospective operating points (common subject set; better / sig better / sig worse of n settings;"
          " mean diff with dataset-cluster bootstrap 95% CI)")
    for metric in OPS:
        for vs in ["ens_msp", "gate", "mon_pert", "mon_2s", "mon_noMC"]:
            x = r[(r.metric == metric) & (r.vs == vs)]
            if x.empty:
                continue
            m, lo, hi = cluster_ci(x["diff"], x.ds, np.random.default_rng(0))
            print(f"  {metric:13s} vs {vs:9s} n={len(x):2d} better={x.better.sum():2d} sig={x.sig_better.sum():2d} "
                  f"worse_sig={x.sig_worse.sum():2d}  diff {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  subjects/setting "
                  f"{x.n.min()}-{x.n.max()}")

    print("\n== frozen threshold (deployable), pooled: PAE vs PAE without MC dropout, and vs MSP / Gate")
    fr = []
    for arch in ARCHS:
        for ds in DS:
            d = load(f"f_{arch}_{ds}{sfx}")
            if d is None or "f_cov" not in d:
                continue
            x = d[d.cond == "POOLED"].groupby("method")[["f_cov", "f_wcr", "f_ccr", "aurc"]].mean() * 100
            fr.append(dict(arch=arch, ds=ds, **{f"{m}_{k}": x.loc[m, k] for m in ["mon_noDT", "mon_noMC", "ens_msp", "gate"]
                                                for k in ["f_cov", "f_wcr", "f_ccr", "aurc"]}))
    fr = pd.DataFrame(fr)
    if len(fr):
        for k in ["f_cov", "f_wcr", "f_ccr", "aurc"]:
            dd = fr[f"mon_noMC_{k}"] - fr[f"mon_noDT_{k}"]
            print(f"  noMC - PAE {k:6s}: mean {dd.mean():+.2f}, max |diff| {dd.abs().max():.2f} "
                  f"({fr.loc[dd.abs().idxmax(), 'arch']} {fr.loc[dd.abs().idxmax(), 'ds']})")

    print("\n== Brier skill of the PAE score for ensemble errors (pooled), per dataset (mean over decoders)")
    bs = []
    for arch in ARCHS:
        for ds in DS:
            d = load(f"f_{arch}_{ds}{sfx}")
            if d is None or "brier_const" not in d:
                continue
            x = d[(d.cond == "POOLED") & (d.method == "mon_noDT")]
            bs.append(dict(arch=arch, ds=ds, brier=x.brier.mean(), bss_oracle=1 - x.brier.mean() / x.brier_const.mean(),
                           bss_meta=1 - x.brier.mean() / x.brier_const_meta.mean(), ece=x.ece.mean()))
    bs = pd.DataFrame(bs)
    if len(bs):
        print(bs.groupby("ds")[["brier", "bss_oracle", "bss_meta", "ece"]].mean().round(3).to_string())
        print("  all settings: BSS(oracle) %.3f [%.3f, %.3f], BSS(meta) %.3f [%.3f, %.3f]" % (
            bs.bss_oracle.mean(), bs.bss_oracle.min(), bs.bss_oracle.max(),
            bs.bss_meta.mean(), bs.bss_meta.min(), bs.bss_meta.max()))


if __name__ == "__main__":
    main()
