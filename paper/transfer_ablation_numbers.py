"""Numbers for the transfer and ablation subsections (EEGNet, final grid): pooled AURC of PAE (mon_noDT) trained
on other datasets or with a reduced generator, against the within-dataset PAE, Gate, MSP and the monitor without
exposure (mon_clean) / with signal-quality features only (mon_sq).

    python scripts/transfer_ablation_numbers.py
"""
import glob
import warnings

import pandas as pd
from scipy.stats import wilcoxon

import _paths

warnings.filterwarnings("ignore")
R = _paths.config.RESULTS
DS = ["2a", "2b", "obmi", "bench", "mssvep", "won", "merp"]
MI = ["2a", "2b", "obmi"]
PAE = "mon_noDT"


def pooled(path, methods):
    d = pd.read_csv(path)
    s = d[d.cond == "POOLED"].groupby(["subj", "method"]).aurc.mean().unstack() * 100
    return s[[m for m in methods if m in s.columns]]


def cmp(a, b):
    return f"{(a - b).mean():+.2f} (p={wilcoxon(a, b).pvalue:.2g})"


base = {}
for ds in DS:
    b = pooled(R / f"f_eegnet_{ds}" / "safe_lr_cov0.9.csv", [PAE, "gate", "ens_msp", "mon_clean", "mon_sq"])
    rev = pooled(R / f"f_eegnet_{ds}" / "review_metrics.csv", [PAE, "mon_clean"])
    b[PAE] = rev[PAE]
    b["mon_clean"] = rev["mon_clean"]
    base[ds] = b

print("== transfer (PAE trained only on the listed datasets; diff = transfer - other)")
for ds in DS:
    for f in sorted(glob.glob(str(R / f"f_eegnet_{ds}" / "safe_lr_cov0.9_xf_*only.csv"))):
        raw = f.split("_xf_", 1)[1].removesuffix("only.csv")
        src = [tok.removeprefix("f_eegnet_").removeprefix("eegnet_") for tok in raw.split("+")]
        if set(src) == set(DS) - {ds}:
            kind = "LODO"
        elif set(src) <= set(MI):
            kind = "MI"
        else:
            kind = "other"
        x = pooled(f, [PAE])[PAE]
        b = base[ds].loc[x.index]
        print(f"  {ds:6s} <- {'+'.join(src):26s} [{kind:4s}] transfer {x.mean():5.2f} | within {b[PAE].mean():5.2f} "
              f"diff {cmp(x, b[PAE])} | Gate {b.gate.mean():5.2f} diff {cmp(x, b.gate)} | MSP {b.ens_msp.mean():5.2f} diff {cmp(x, b.ens_msp)}")

print("\n== ablations (diff = variant - full PAE)")
for ds in DS:
    b = base[ds]
    out = [f"PAE {b[PAE].mean():5.2f}", f"no-exp {cmp(b.mon_clean, b[PAE])}", f"SQ-only {cmp(b.mon_sq, b[PAE])}"]
    for sfx in ("noise", "transient", "r1", "r2"):
        x = pooled(R / f"f_eegnet_{ds}" / f"safe_lr_cov0.9_{sfx}.csv", [PAE])[PAE]
        out.append(f"{sfx} {cmp(x, b[PAE].loc[x.index])}")
    print(f"  {ds:6s} " + " | ".join(out))
