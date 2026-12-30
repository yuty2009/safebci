"""Reproducible analysis entry point for the three supplementary analyses reported in the manuscript:
  1. Generator severity and gain-drift filtering ablations on the four EEGNet datasets with local feature packages
     (MI-IV2a, MI-IV2b, MI-OpenBMI, SSVEP-Mobile) -> results/paper/tables/generator_severity.csv
  2. Retrospective threshold-reset illustration (90th percentile within each test condition without class labels)
     -> results/paper/tables/threshold_reset.csv
  3. Expert-flagged artifact subgroup analysis on MI-IV2a and MI-IV2b (event 1023)
     -> results/paper/tables/expert_flags.csv

All paths are resolved via safebci.config (no hardcoded machine paths).

    python scripts/supplementary_analyses.py [--out results/paper/tables]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from _paths import PAPER_RESULTS, config
from safebci.monitor.metrics import aurc, auroc
from safebci.monitor.scoring import (
    FEAT_ALL,
    all_scores,
    conds_of,
    fit_monitor,
    load,
    meta_xy,
)

COL = {n: i for i, n in enumerate(FEAT_ALL)}
NODT = [COL[n] for n in FEAT_ALL if not n.startswith(("dsq", "tta"))]
FOUR_DS = [("2a", "MI-IV2a"), ("2b", "MI-IV2b"), ("obmi", "MI-OpenBMI"), ("mssvep", "SSVEP-Mobile")]


def _meta_filtered(rec, snr_lo=None, snr_hi=None, keep_gain=True):
    """Filter stored meta-data examples by SNR bounds and gain inclusion (clean trials always kept)."""
    X = np.concatenate([rec["meta/f"], rec["meta/sq"]], 1)
    rep = rec["meta/rep"]
    kind = rec["meta/kind"]
    snr = rec["meta/snr"]
    is_clean = rep == 0
    is_gain = (rep > 0) & (kind == "gain")
    is_add = (rep > 0) & (kind != "gain")
    m_add = is_add.copy()
    if snr_lo is not None:
        m_add &= snr >= snr_lo
    if snr_hi is not None:
        m_add &= snr <= snr_hi
    keep = is_clean | m_add | (is_gain if keep_gain else np.zeros_like(is_gain))
    return np.nan_to_num(X[keep], nan=0.0), rec["meta/wrong"][keep]


def run_generator_severity(out_dir: Path):
    """1. Generator severity and gain-drift ablations on four EEGNet datasets."""
    variants = [
        ("full", None, None, True),
        ("mild_6_18_nogain", 6.0, 18.0, False),
        ("mild_3_18_gain", 3.0, 18.0, True),
        ("mid_m6_12_gain", -6.0, 12.0, True),
        ("strong_m12_3_gain", -12.0, 3.0, True),
        ("no_gain", None, None, False),
    ]
    rows = []
    for ds, dname in FOUR_DS:
        data = load(f"f_eegnet_{ds}")
        subj_scores = {name: {} for name, *_ in variants}
        for (subj, seed), rec in data.items():
            others = [v for (s, sd), v in data.items() if s != subj and sd == seed]
            cs = conds_of(rec)
            cpool = np.concatenate([rec[f"{c}/probs"].mean(0).argmax(1) == rec[f"{c}/y"] for c in cs])
            for vname, lo, hi, kg in variants:
                Xo = np.concatenate([_meta_filtered(r, lo, hi, kg)[0] for r in others])
                yo = np.concatenate([_meta_filtered(r, lo, hi, kg)[1] for r in others])
                mon = fit_monitor(Xo, yo, "lr", NODT)
                S = all_scores(rec, {"pae": (mon, NODT)})
                u = np.concatenate([S[c]["pae"] for c in cs])
                subj_scores[vname].setdefault(subj, []).append(aurc(u, cpool) * 100.0)
        base = pd.Series({s: np.mean(v) for s, v in subj_scores["full"].items()})
        for vname, lo, hi, kg in variants:
            cur = pd.Series({s: np.mean(v) for s, v in subj_scores[vname].items()}).loc[base.index]
            diff = cur - base
            p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
            rows.append(dict(
                dataset=dname, variant=vname, snr_lo=lo, snr_hi=hi, keep_gain=kg,
                n_subj=len(base), aurc_mean=cur.mean(), diff_vs_full=diff.mean(), wilcoxon_p=p,
            ))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "generator_severity.csv", index=False)
    print("== Generator severity ablation ==")
    print(df.to_string(index=False))
    return df


def run_threshold_reset(out_dir: Path):
    """2. Retrospective illustration: resetting tau to the empirical 90th percentile within each test condition."""
    cases = [
        ("f_eegnet_2a", "MI-IV2a", "clean"),
        ("f_eegnet_2a", "MI-IV2a", "emg_0dB"),
        ("f_eegnet_2b", "MI-IV2b", "clean"),
        ("f_eegnet_mssvep", "SSVEP-Mobile", "clean"),
        ("f_eegnet_mssvep", "SSVEP-Mobile", "run2.0"),
    ]
    rows = []
    cache = {}
    for tag, dname, cond in cases:
        if tag not in cache:
            cache[tag] = load(tag)
        data = cache[tag]
        per_subj = {}
        for (subj, seed), rec in data.items():
            if f"{cond}/probs" not in rec:
                continue
            others = [v for (s, sd), v in data.items() if s != subj and sd == seed]
            Xo = np.concatenate([meta_xy(r)[0] for r in others])
            yo = np.concatenate([meta_xy(r)[1] for r in others])
            mon = fit_monitor(Xo, yo, "lr", NODT)
            S = all_scores(rec, {"pae": (mon, NODT)})
            u = S[cond]["pae"]
            corr = rec[f"{cond}/probs"].mean(0).argmax(1) == rec[f"{cond}/y"]
            tau_static = np.quantile(S["cal"]["pae"], 0.9)
            tau_reset = np.quantile(u, 0.9)
            k_st = u <= tau_static
            k_rs = u <= tau_reset
            per_subj.setdefault(subj, []).append((
                corr.mean() * 100.0,
                k_st.mean() * 100.0,
                (k_st & ~corr).mean() * 100.0,
                k_rs.mean() * 100.0,
                (k_rs & ~corr).mean() * 100.0,
            ))
        arr = np.array([np.mean(v, axis=0) for v in per_subj.values()])
        rows.append(dict(
            dataset=dname, condition=cond, n_subj=len(per_subj),
            acc=arr[:, 0].mean(), static_cov=arr[:, 1].mean(), static_wcr=arr[:, 2].mean(),
            reset_cov=arr[:, 3].mean(), reset_wcr=arr[:, 4].mean(),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "threshold_reset.csv", index=False)
    print("\n== Retrospective threshold reset ==")
    print(df.to_string(index=False))
    return df


def run_expert_flags(out_dir: Path):
    """3. Expert-flagged artifact subgroup analysis on MI-IV2a and MI-IV2b (event 1023).

    Computes flag prevalence directly from local EEGNet NPZ records (same clean evaluation trials across decoders),
    per-method flag-detection AUROC for the nine matching Table IV rules from safe_lr_cov0.9.csv across all six settings, and
    flagged/unflagged subgroup metrics wherever local NPZ packages are present.
    """
    # Nine rules in safe_lr_cov0.9.csv that match Table IV exactly (excluding legacy 22-feature mon_clean)
    paper_methods = ["ens_msp", "ens_mi", "mcd_mi", "energy", "maha", "sq_lv", "sq_riem", "gate", "mon_noDT"]
    rows = []
    det_rows = []
    for ds, dname in [("2a", "MI-IV2a"), ("2b", "MI-IV2b")]:
        # Derive dataset flag prevalence directly from EEGNet NPZ art_clean (no hardcoded constants)
        eg_data = load(f"f_eegnet_{ds}")
        ds_flag_pct = float(pd.Series({s: np.mean([r["art_clean"].astype(bool).mean() * 100.0
                                                   for (s2, _), r in eg_data.items() if s2 == s])
                                       for s in sorted({k[0] for k in eg_data})}).mean()) if eg_data else np.nan
        for arch, aname in [("eegnet", "EEGNet"), ("shallow", "Shallow"), ("deep", "Deep")]:
            tag = f"f_{arch}_{ds}"
            csv_p = config.RESULTS / tag / "safe_lr_cov0.9.csv"
            det_min = det_max = det_pae = np.nan
            acc_flag_csv = acc_clean_csv = np.nan
            n_csv = 0
            if csv_p.exists():
                df_csv = pd.read_csv(csv_p)
                fl_all = df_csv[df_csv.cond == "real_art_flagged"]
                n_csv = int(fl_all.subj.nunique())
                m_det = fl_all.groupby(["method", "subj"]).det.mean().groupby("method").mean() * 100.0
                for m, v in m_det.items():
                    lbl = "mon_clean_full" if m == "mon_clean" else m
                    det_rows.append(dict(dataset=dname, decoder=aname, method=lbl,
                                         in_paper_table=(m in paper_methods), n_subj=n_csv, det_auroc=v))
                m_paper = m_det[[m for m in paper_methods if m in m_det.index]]
                det_min, det_max = float(m_paper.min()), float(m_paper.max())
                det_pae = float(m_det.get("mon_noDT", np.nan))
                acc_flag_csv = float(fl_all[fl_all.method == "mon_noDT"].groupby("subj").acc.mean().mean() * 100.0)
                acc_clean_csv = float(df_csv[(df_csv.cond == "clean") & (df_csv.method == "mon_noDT")].groupby("subj").acc.mean().mean() * 100.0)

            data = load(tag)
            if not data:
                rows.append(dict(
                    dataset=dname, decoder=aname, source="safe_lr_cov0.9.csv", n_subj=n_csv,
                    flag_pct=ds_flag_pct, acc_clean_all=acc_clean_csv, acc_flag=acc_flag_csv, acc_unflag=np.nan,
                    det_auroc_pae=det_pae, det_auroc_min9=det_min, det_auroc_max9=det_max,
                    wcr_flag=np.nan, wcr_unflag=np.nan, err_auroc_flag=np.nan, err_auroc_unflag=np.nan,
                    riem_med_flag=np.nan, riem_med_unflag=np.nan,
                ))
                continue
            has_feats = all("meta/f" in rec for rec in data.values())
            per_subj = {}
            for (subj, seed), rec in data.items():
                art = rec["art_clean"].astype(bool)
                corr = rec["clean/probs"].mean(0).argmax(1) == rec["clean/y"]
                entry = dict(
                    flag_pct=art.mean() * 100.0,
                    acc_clean_all=corr.mean() * 100.0,
                    acc_flag=corr[art].mean() * 100.0 if art.any() else np.nan,
                    acc_unflag=corr[~art].mean() * 100.0 if (~art).any() else np.nan,
                    wcr_flag=np.nan, wcr_unflag=np.nan,
                    err_auroc_flag=np.nan, err_auroc_unflag=np.nan,
                    riem_med_flag=np.nan, riem_med_unflag=np.nan,
                )
                if has_feats and arch == "eegnet":
                    others = [v for (s, sd), v in data.items() if s != subj and sd == seed]
                    Xo = np.concatenate([meta_xy(r)[0] for r in others])
                    yo = np.concatenate([meta_xy(r)[1] for r in others])
                    mon = fit_monitor(Xo, yo, "lr", NODT)
                    S = all_scores(rec, {"pae": (mon, NODT)})
                    u = S["clean"]["pae"]
                    tau = np.quantile(S["cal"]["pae"], 0.9)
                    keep = u <= tau
                    riem = S["clean"]["sq_riem"]
                    if art.any():
                        entry["wcr_flag"] = (keep[art] & ~corr[art]).mean() * 100.0
                        entry["riem_med_flag"] = float(np.median(riem[art]))
                        if 0 < corr[art].sum() < art.sum():
                            entry["err_auroc_flag"] = auroc(u[art & ~corr], u[art & corr]) * 100.0
                    if (~art).any():
                        entry["wcr_unflag"] = (keep[~art] & ~corr[~art]).mean() * 100.0
                        entry["riem_med_unflag"] = float(np.median(riem[~art]))
                        if 0 < corr[~art].sum() < (~art).sum():
                            entry["err_auroc_unflag"] = auroc(u[(~art) & ~corr], u[(~art) & corr]) * 100.0
                per_subj.setdefault(subj, []).append(entry)
            sub_df = pd.DataFrame({s: pd.DataFrame(v).mean() for s, v in per_subj.items()}).T
            src_lbl = "npz+features+csv" if (has_feats and arch == "eegnet") else "npz_preds+csv"
            row = dict(dataset=dname, decoder=aname, source=src_lbl, n_subj=len(sub_df),
                       det_auroc_pae=det_pae, det_auroc_min9=det_min, det_auroc_max9=det_max)
            for k in sub_df.columns:
                row[k] = sub_df[k].mean()
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "expert_flags.csv", index=False)
    det_df = pd.DataFrame(det_rows)
    det_df.to_csv(out_dir / "expert_flags_det_auroc.csv", index=False)
    print("\n== Expert-flagged artifact subgroup ==")
    print(df.to_string(index=False))
    p9 = det_df[det_df.in_paper_table]
    print(f"Flag-detection AUROC range across 9 matching paper rules (6 settings): {p9.det_auroc.min():.2f}% to {p9.det_auroc.max():.2f}%")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PAPER_RESULTS / "tables"))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_generator_severity(out_dir)
    run_threshold_reset(out_dir)
    run_expert_flags(out_dir)


if __name__ == "__main__":
    main()
