"""Results of the three review experiments (P300 block grouping, natural P300 test ratio, Gaussian control generator).

  block   : f_{arch}_{won,merp}_blk  vs  f_{arch}_{won,merp}     (calibration epochs grouped in time blocks)
  natural : f_{arch}_{won,merp}_blknat                            (natural target/non-target ratio at test)
  gap     : f_{arch}_won_blkg / _blkgnat                          (Won2022 blocks with a 5-epoch gap between blocks)
  gauss   : f_eegnet_{ds}_gauss      vs  f_eegnet_{ds}            (white noise / scaling instead of the procedural generator)

Per setting: clean accuracy, pooled AURC of PAE / Gate / MSP and subject-level Wilcoxon tests, and the wrong-command
rate at a correct-command rate of 10 % (review_metrics.csv).

    python scripts/review_new.py
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from _paths import config

warnings.filterwarnings("ignore")
R = config.RESULTS


def pooled(tag, metric="aurc"):
    p = R / tag / "review_metrics.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    return d[d.cond == "POOLED"].groupby(["subj", "method"])[metric].mean().unstack() * 100


def clean_acc(tag):
    d = pd.read_csv(R / tag / "safe_lr_cov0.9.csv")
    return 100 * d[(d.cond == "clean") & (d.method == "ens_msp")].groupby("subj").acc.mean()


def pw(a, b):
    d = (a - b).dropna()
    return d.mean(), wilcoxon(d).pvalue if len(d) > 5 and (d != 0).any() else np.nan


def summary(tag):
    a = pooled(tag)
    if a is None:
        return None
    w = pooled(tag, "wcr@ccr=0.1")
    r = dict(tag=tag, n=len(a), acc=clean_acc(tag).mean(), PAE=a.mon_noDT.mean(), Gate=a.gate.mean(),
             MSP=a.ens_msp.mean())
    r["dGate"], r["pGate"] = pw(a.mon_noDT, a.gate)
    r["dMSP"], r["pMSP"] = pw(a.mon_noDT, a.ens_msp)
    r["wcr_PAE"], r["wcr_Gate"], r["wcr_MSP"] = w.mon_noDT.mean(), w.gate.mean(), w.ens_msp.mean()
    r["dwGate"], r["pwGate"] = pw(w.mon_noDT, w.gate)
    r["dwMSP"], r["pwMSP"] = pw(w.mon_noDT, w.ens_msp)
    return r


def main():
    pd.set_option("display.width", 250)
    rows = []
    for arch in ["eegnet", "shallow", "deep"]:
        for ds in ["won", "merp"]:
            for sfx in ["", "_blk", "_blknat", "_blkg", "_blkgnat"]:
                r = summary(f"f_{arch}_{ds}{sfx}")
                if r:
                    rows.append(r)
    for ds in ["2a", "2b", "obmi", "bench", "mssvep", "won", "merp"]:
        for sfx in ["", "_gauss"]:
            r = summary(f"f_eegnet_{ds}{sfx}")
            if r:
                rows.append(r)
    df = pd.DataFrame(rows).set_index("tag")
    print(df.round(3).to_string())
    df.to_csv(R / "review_new.csv")

    print("\n== P300 natural ratio: composition of accepted epoch decisions at the frozen threshold (pooled, %)")
    for arch in ["eegnet", "shallow", "deep"]:
        for tag in [f"f_{arch}_won_blkgnat", f"f_{arch}_merp_blknat"]:
            p = R / tag / "review_metrics.csv"
            if not p.exists():
                continue
            d = pd.read_csv(p)
            if "f_hit" not in d:
                continue
            d = d[d.cond == "POOLED"].groupby(["subj", "method"])[["f_cov", "f_hit", "f_fa", "f_acc_tfrac"]].mean()
            m = 100 * d.groupby("method").mean()
            print(f"  {tag}")
            print(m.loc[[k for k in ["ens_msp", "gate", "mon_noDT"] if k in m.index]].round(1).to_string())

    print("\n== Gaussian control vs procedural generator (PAE pooled AURC, same subjects; + = gauss worse)")
    for ds in ["2a", "2b", "obmi", "bench", "mssvep", "won", "merp"]:
        a, b = pooled(f"f_eegnet_{ds}_gauss"), pooled(f"f_eegnet_{ds}")
        if a is None:
            continue
        d, p = pw(a.mon_noDT, b.mon_noDT)
        wa, wb = pooled(f"f_eegnet_{ds}_gauss", "wcr@ccr=0.1"), pooled(f"f_eegnet_{ds}", "wcr@ccr=0.1")
        dw, pw_ = pw(wa.mon_noDT, wb.mon_noDT)
        print(f"  {ds:7s} gauss {a.mon_noDT.mean():.2f} proc {b.mon_noDT.mean():.2f} diff {d:+.2f} (p={p:.3g}) | "
              f"gauss vs Gate {a.mon_noDT.mean() - a.gate.mean():+.2f} | wcr@ccr10 diff {dw:+.2f} (p={pw_:.3g})")
    if "mssvep" in "".join(df.index):
        for ds in ["mssvep", "merp"]:
            p1, p2 = R / f"f_eegnet_{ds}_gauss" / "review_metrics.csv", R / f"f_eegnet_{ds}" / "review_metrics.csv"
            if p1.exists() and p2.exists():
                a = pd.read_csv(p1)
                b = pd.read_csv(p2)
                for c in ["walk0.8", "walk1.6", "run2.0"]:
                    x = a[(a.cond == c) & (a.method == "mon_noDT")].groupby("subj").aurc.mean() * 100
                    y = b[(b.cond == c) & (b.method == "mon_noDT")].groupby("subj").aurc.mean() * 100
                    print(f"  {ds} {c}: within-speed AURC gauss {x.mean():.2f} proc {y.mean():.2f}")


if __name__ == "__main__":
    main()
