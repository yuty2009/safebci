"""All numbers quoted in the Results text, from the final grid (results/f_*/safe_lr_cov0.9*.csv).

    python scripts/paper_numbers.py
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import _paths

warnings.filterwarnings("ignore")
R = _paths.config.RESULTS
DS = ["2a", "2b", "obmi", "bench", "mssvep", "won", "merp"]
ARCH = ["eegnet", "shallow", "deep"]
PAE, METH = "mon_noDT", ["ens_msp", "ens_mi", "mcd_mi", "energy", "maha", "sq_lv", "sq_riem", "gate", "mon_clean"]
NAT = ["walk0.8", "walk1.6", "run2.0"]


def load(tag):
    p = R / tag / "safe_lr_cov0.9.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    rp = R / tag / "review_metrics.csv"
    if rp.exists() and not tag.endswith("_aug"):
        rev = pd.read_csv(rp)
        # Overlay canonical 17-feature mon_noDT, mon_clean, ens_msp, gate from review_metrics.csv
        shared = {"ens_msp", "gate", "mon_clean", PAE}
        keep = df[~df.method.isin(shared)].copy()
        rm = rev[rev.method.isin(shared)].rename(columns={"f_cov": "cov", "f_wcr": "wcr", "f_ccr": "ccr"})
        cols = [c for c in keep.columns if c in rm.columns]
        # Preserve real_art_flagged rows from safe_lr_cov0.9.csv
        fl = df[(df.cond == "real_art_flagged") & (df.method.isin(shared))]
        df = pd.concat([keep, fl, rm[cols]], ignore_index=True)
    return df


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    adj[o] = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])
    return np.minimum(adj, 1)


def subj_mean(d, cond, metric):
    return d[d.cond == cond].groupby(["subj", "method"])[metric].mean().unstack() * 100


# ---------------------------------------------------------------- 1. main comparison
print("== 1. pooled AURC: PAE vs baselines")
for aug in ("", "_aug"):
    rows = []
    for a in ARCH:
        for ds in DS:
            d = load(f"f_{a}_{ds}{aug}")
            s = subj_mean(d, "POOLED", "aurc")
            r = dict(cfg=f"{a}_{ds}", best=s[METH + [PAE]].mean().idxmin())
            for m in ("gate", "ens_msp"):
                r[f"d_{m}"] = (s[PAE] - s[m]).mean()
                r[f"p_{m}"] = wilcoxon(s[PAE], s[m]).pvalue
            r["d_all_baselines_min"] = (s[PAE].mean() - s[METH].mean().min())
            rows.append(r)
    t = pd.DataFrame(rows)
    for m in ("gate", "ens_msp"):
        t[f"h_{m}"] = holm(t[f"p_{m}"])
        print(f"  [{aug or 'base'}] vs {m}: better {int((t[f'd_{m}'] < 0).sum())}/{len(t)}, sig {int(((t[f'd_{m}'] < 0) & (t[f'p_{m}'] < .05)).sum())},"
              f" Holm-sig {int(((t[f'd_{m}'] < 0) & (t[f'h_{m}'] < .05)).sum())}, sig worse {int(((t[f'd_{m}'] > 0) & (t[f'p_{m}'] < .05)).sum())},"
              f" mean diff {t[f'd_{m}'].mean():+.2f} (range {t[f'd_{m}'].min():+.2f}..{t[f'd_{m}'].max():+.2f})")
    # one test across datasets (Demsar 2006): mean difference over the three decoders per dataset, Wilcoxon over datasets
    t["ds"] = [c.split("_", 1)[1] for c in t.cfg]
    for m in ("gate", "ens_msp"):
        dd = t.groupby("ds")[f"d_{m}"].mean()
        print(f"  [{aug or 'base'}] vs {m} across datasets: lower on {int((dd < 0).sum())}/{len(dd)}, "
              f"Wilcoxon p={wilcoxon(dd).pvalue:.3g}; across settings Wilcoxon p={wilcoxon(t[f'd_{m}']).pvalue:.2g}")
    print(f"  [{aug or 'base'}] PAE best of all rules in {int((t.best == PAE).sum())}/{len(t)}; others best: "
          + ", ".join(f"{c}:{b}" for c, b in zip(t.cfg, t.best) if b != PAE))
    print(f"  [{aug or 'base'}] PAE minus best baseline (mean over cfgs): {t.d_all_baselines_min.mean():+.2f}")

# ---------------------------------------------------------------- 2. behaviour at the frozen threshold
print("\n== 2. frozen threshold: mean over perturbed / natural conditions (subjects, then datasets), base decoders")
for a in ARCH:
    acc_rows = []
    for ds in DS:
        d = load(f"f_{a}_{ds}")
        conds = [c for c in d.cond.unique() if c not in ("clean", "POOLED", "real_art_flagged")]
        for m in ("ens_msp", "gate", PAE):
            for c in ["clean"] + conds:
                x = d[(d.cond == c) & (d.method == m)].groupby("subj")[["cov", "wcr", "ccr", "acc"]].mean().mean() * 100
                acc_rows.append(dict(ds=ds, method=m, cond="clean" if c == "clean" else "pert", **x))
    t = pd.DataFrame(acc_rows).groupby(["ds", "method", "cond"]).mean().groupby(["method", "cond"]).mean()
    print(f"  {a}:\n" + t[["cov", "wcr", "ccr"]].round(1).to_string())

print("\n== 2b. EEGNet: MSP coverage on conditions with accuracy <= half of clean accuracy")
for ds in DS:
    d = load(f"f_eegnet_{ds}")
    acc = d[d.method == "ens_msp"].groupby("cond").acc.mean()
    bad = [c for c in acc.index if c not in ("clean", "POOLED", "real_art_flagged") and acc[c] <= 0.5 * acc["clean"]]
    if bad:
        cov = d[(d.method.isin(["ens_msp", "gate", PAE])) & (d.cond.isin(bad))].groupby("method")["cov"].mean() * 100
        print(f"  {ds}: {len(bad)} conds ({', '.join(bad)}): cov MSP {cov['ens_msp']:.1f}, Gate {cov['gate']:.1f}, PAE {cov[PAE]:.1f}")

# ---------------------------------------------------------------- 3. risk-coverage curves (EEGNet)
print("\n== 3. EEGNet pooled selective risk at coverage 20 / 50 (review_metrics.csv) and 80 % (safe_lr_cov0.9_rc.csv)")
for ds in DS:
    rev = pd.read_csv(R / f"f_eegnet_{ds}" / "review_metrics.csv")
    rev = rev[(rev.cond == "POOLED") & (rev.method.isin(["ens_msp", "gate", PAE]))]
    rc = pd.read_csv(R / f"f_eegnet_{ds}" / "safe_lr_cov0.9_rc.csv")
    rc80 = rc[rc.method.isin(["ens_msp", "gate", PAE])].groupby(["method", "cov"]).risk.mean().unstack()[0.8] * 100
    parts = []
    for m in ("ens_msp", "gate", PAE):
        sub = rev[rev.method == m].groupby("subj")
        r20, r50 = sub["risk@0.2"].mean().mean() * 100, sub["risk@0.5"].mean().mean() * 100
        parts.append(f"{m}: {r20:.1f}/{r50:.1f}/{rc80.loc[m]:.1f}")
    print(f"  {ds:6s} " + "  ".join(parts))

# ---------------------------------------------------------------- 4. mobile datasets, all decoders
print("\n== 4. mobile: per speed, cov / wcr / ccr (EEGNet in tables/mobile.tex); here all decoders, run 2.0 m/s")
for ds in ("mssvep", "merp"):
    for a in ARCH:
        d = load(f"f_{a}_{ds}")
        s = d[(d.cond.isin(["clean", "run2.0"])) & (d.method.isin(["ens_msp", "gate", PAE]))]
        t = s.groupby(["cond", "method"])[["acc", "cov", "wcr", "ccr"]].mean().unstack(0) * 100
        print(f"  {ds} {a}:  " + "  ".join(f"{m}: cov {t.loc[m, ('cov', 'clean')]:.0f}->{t.loc[m, ('cov', 'run2.0')]:.0f}"
                                         f" wcr {t.loc[m, ('wcr', 'clean')]:.1f}->{t.loc[m, ('wcr', 'run2.0')]:.1f}" for m in t.index)
              + f"  | acc {t.loc[PAE, ('acc', 'clean')]:.1f}->{t.loc[PAE, ('acc', 'run2.0')]:.1f}")

# ---------------------------------------------------------------- 5. exposure training: accuracy change
print("\n== 5. exposure training: accuracy (aug - base), mean over subjects, Wilcoxon")
for ds in DS:
    for a in ARCH:
        b, g = load(f"f_{a}_{ds}"), load(f"f_{a}_{ds}_aug")
        conds = ["clean"] + ([c for c in NAT if c in b.cond.unique()] if ds in ("mssvep", "merp") else ["POOLED"])
        out = []
        for c in conds:
            x = b[(b.cond == c) & (b.method == "ens_msp")].groupby("subj").acc.mean() * 100
            y = g[(g.cond == c) & (g.method == "ens_msp")].groupby("subj").acc.mean() * 100
            out.append(f"{c} {(y - x).mean():+.1f} (p={wilcoxon(y, x).pvalue:.2g})")
        print(f"  {ds:6s} {a:7s} " + "; ".join(out))
