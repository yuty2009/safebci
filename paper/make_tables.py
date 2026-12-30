"""LaTeX tables for the paper from results/<tag>/safe_lr_cov0.9.csv of the final grid (tags f_{arch}_{ds}[_aug]).

    python scripts/make_tables.py [--pae mon_noDT] [--out results/paper/tables]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from _paths import PAPER_RESULTS, config

DATASETS = [("2a", "MI-IV2a", "MI"), ("2b", "MI-IV2b", "MI"), ("obmi", "MI-OpenBMI", "MI"),
            ("bench", "SSVEP-Bench", "SSVEP"), ("mssvep", "SSVEP-Mobile", "SSVEP"),
            ("won", "P300-Won2022", "P300"), ("merp", "P300-MobileERP", "P300")]
ARCHS = [("eegnet", "EEGNet"), ("shallow", "Shallow"), ("deep", "Deep")]
BASE = [("ens_msp", "MSP"), ("ens_mi", "MI$_{\\mathrm{ens}}$"), ("mcd_mi", "MI$_{\\mathrm{MCD}}$"), ("energy", "Energy"),
        ("maha", "Maha."), ("sq_lv", "LogVar"), ("sq_riem", "Riem."), ("gate", "Gate"), ("mon_clean", "No-exp.")]


def load(tag):
    p = config.RESULTS / tag / "safe_lr_cov0.9.csv"
    return pd.read_csv(p) if p.exists() else None


def load_review(tag):
    p = config.RESULTS / tag / "review_metrics.csv"
    return pd.read_csv(p) if p.exists() else None


def pooled(df, metric="aurc"):
    return df[df.cond == "POOLED"].groupby(["subj", "method"])[metric].mean().unstack() * 100


def main_table(pae, aug=False):
    cols = BASE + [(pae, "PAE")]
    lines = []
    wins = sig = n = 0
    for ds, dname, par in DATASETS:
        for ai, (arch, aname) in enumerate(ARCHS):
            tag = f"f_{arch}_{ds}" + ("_aug" if aug else "")
            df = load(tag)
            if df is None:
                continue
            d = pooled(df)
            if not aug:
                rev = load_review(tag)
                if rev is not None:
                    r = pooled(rev)
                    for m in ("mon_clean", pae):
                        if m in r.columns:
                            d[m] = r[m]
            means = {m: d[m].mean() for m, _ in cols}
            best_m = min(means, key=means.get)
            cells = []
            for m, _ in cols:
                v = f"{means[m]:.1f}"
                if m != pae:
                    p = wilcoxon(d[pae], d[m]).pvalue
                    if means[pae] < means[m] and p < 0.05:
                        v += "$^{*}$"
                if m == best_m:
                    v = "\\textbf{" + v + "}"
                cells.append(v)
            g = d[pae] - d["gate"]
            n += 1
            wins += g.mean() < 0
            sig += (g.mean() < 0) and wilcoxon(d[pae], d["gate"]).pvalue < 0.05
            first = f"\\multirow{{3}}{{*}}{{{dname}}}" if ai == 0 else ""
            lines.append(f"{first} & {aname} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    head = " & ".join(lbl for _, lbl in cols)
    tex = ("\\begin{table*}[!t]\n\\centering\n\\caption{Standard decoders: pooled AURC (\\%, lower is better) of all rejection rules, mean over subjects. "
           "MSP: ensemble maximum softmax probability; MI$_{\\mathrm{ens}}$: deep-ensemble mutual information; MI$_{\\mathrm{MCD}}$: MC-dropout mutual information; "
           "Maha.: Mahalanobis distance; LogVar: channel log-variance; Riem.: Riemannian distance; No-exp.: monitor trained without exposure. "
           "$^{*}$: PAE significantly lower (two-sided Wilcoxon signed-rank, $p<0.05$, uncorrected). Best in bold.}\n"
           "\\label{tab:main" + ("_aug" if aug else "") + "}\n\\setlength{\\tabcolsep}{3pt}\n"
           "\\begin{tabular}{ll" + "c" * len(cols) + "}\n\\toprule\nDataset & Decoder & " + head + " \\\\\n\\midrule\n"
           + "\n".join(lines[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    return tex, dict(n=n, wins=int(wins), sig=int(sig))


def aug_table(pae):
    """Exposure-trained decoders: clean accuracy (standard -> exposure) and pooled AURC of MSP, Gate and PAE."""
    lines = []
    for ds, dname, par in DATASETS:
        for ai, (arch, aname) in enumerate(ARCHS):
            base, df = load(f"f_{arch}_{ds}"), load(f"f_{arch}_{ds}_aug")
            if base is None or df is None:
                continue
            acc = [x[(x.cond == "clean") & (x.method == "ens_msp")].groupby("subj").acc.mean().mean() * 100 for x in (base, df)]
            d = pooled(df)
            cells = []
            for m in ("ens_msp", "gate"):
                v = f"{d[m].mean():.1f}"
                p = wilcoxon(d[pae], d[m]).pvalue
                if p < 0.05:
                    v += "$^{*}$" if d[pae].mean() < d[m].mean() else "$^{\\dagger}$"
                cells.append(v)
            cells.append(f"\\textbf{{{d[pae].mean():.1f}}}" if d[pae].mean() <= min(d.ens_msp.mean(), d.gate.mean())
                         else f"{d[pae].mean():.1f}")
            first = f"\\multirow{{3}}{{*}}{{{dname}}}" if ai == 0 else ""
            lines.append(f"{first} & {aname} & {acc[0]:.1f} $\\rightarrow$ {acc[1]:.1f} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    return ("\\begin{table}[!t]\n\\centering\n\\caption{Exposure-trained decoders: clean accuracy (\\%) of the standard and the "
            "exposure-trained decoder, and pooled AURC (\\%) of MSP, Gate and PAE on the exposure-trained decoder. "
            "$^{*}$/$^{\\dagger}$: PAE significantly lower/higher (Wilcoxon, $p<0.05$, uncorrected). Bold: PAE lowest of the three.}\n"
            "\\label{tab:main_aug}\n\\setlength{\\tabcolsep}{3pt}\n\\small\n"
            "\\begin{tabular}{llcccc}\n\\toprule\n"
            "& & & \\multicolumn{3}{c}{AURC} \\\\\n\\cmidrule(lr){4-6}\n"
            "Dataset & Decoder & Clean acc. & MSP & Gate & PAE \\\\\n\\midrule\n"
            + "\n".join(lines[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def mobile_table(pae, arch="eegnet"):
    rows = []
    for ds, dname in (("mssvep", "SSVEP-Mobile"), ("merp", "P300-MobileERP")):
        df = load_review(f"f_{arch}_{ds}")
        if df is None:
            continue
        for cond, cname in (("clean", "0 m/s"), ("walk0.8", "0.8 m/s"), ("walk1.6", "1.6 m/s"), ("run2.0", "2.0 m/s")):
            sub = df[df.cond == cond]
            n_sub = sub.subj.nunique()
            lbl = f"{cname} ($n={n_sub}$)" if cond == "run2.0" else cname
            d = sub.groupby(["subj", "method"])[["acc", "f_cov", "f_wcr", "f_ccr"]].mean().groupby("method").mean() * 100
            r = [dname if cond == "clean" else "", lbl, f"{d.loc['ens_msp', 'acc']:.1f}"]
            for m in ("ens_msp", "gate", pae):
                r += [f"{d.loc[m, 'f_cov']:.1f}", f"{d.loc[m, 'f_wcr']:.1f}", f"{d.loc[m, 'f_ccr']:.1f}"]
            rows.append(" & ".join(r) + " \\\\")
        rows.append("\\midrule")
    tex = ("\\begin{table*}[!t]\n\\centering\n\\caption{Real ambulatory recordings (EEGNet): accuracy without rejection, and "
           "coverage / wrong-command rate / correct-command rate (\\%) at the threshold frozen on standing calibration data.}\n"
           "\\label{tab:mobile}\n\\begin{tabular}{llc" + "ccc" * 3 + "}\n\\toprule\n"
           "& & & \\multicolumn{3}{c}{MSP} & \\multicolumn{3}{c}{Gate} & \\multicolumn{3}{c}{PAE} \\\\\n"
           "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-12}\n"
           "Dataset & Speed & Acc & Cov & WCR & CCR & Cov & WCR & CCR & Cov & WCR & CCR \\\\\n\\midrule\n"
           + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    return tex


def replay_table(pae):
    """Character-level P300-Won2022 replay table for main text (55 subjects, natural target ratio, 5-epoch block gap)."""
    rows = []
    for arch, aname in ARCHS:
        p = config.RESULTS / f"f_{arch}_won_blkgnat" / "p300_replay.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d["grp"] = np.where(d.cond == "clean", "Clean", "Corrupted")
        first = True
        for n in (5, 15):
            for grp in ("Clean", "Corrupted"):
                x = d[(d.n_rep == n) & (d.grp == grp)].groupby(["rule", "subj"])[
                    ["correct", "wrong", "acc_issued"]].mean().groupby("rule").mean() * 100
                cells = []
                for rule in ("none", "ens_msp", "gate", pae):
                    cells += [f"{x.loc[rule, 'correct']:.1f}", f"{x.loc[rule, 'wrong']:.1f}"]
                rows.append(f"{aname if first else ''} & {n} & {grp} & " + " & ".join(cells) + " \\\\")
                first = False
        rows.append("\\midrule")
    if not rows:
        return ""
    return ("\\begin{table*}[!t]\n\\centering\n\\caption{Character-level replay of P300-Won2022 online runs "
            "(55 subjects, natural target ratio, 5-epoch block gap; \\% of all characters, remainder withheld). "
            "Epochs rejected at the fixed 90\\% clean-calibration threshold are excluded from row/column logit "
            "accumulation; a character is withheld if fewer than half of its epochs or none of a row/column group "
            "are accepted. Rep.: stimulus repetitions; Corrupted: mean over the 17 controlled conditions.}\n"
            "\\label{tab:replay}\n\\setlength{\\tabcolsep}{4pt}\n"
            "\\begin{tabular}{lllcccccccc}\n\\toprule\n"
            "& & & \\multicolumn{2}{c}{No rejection} & \\multicolumn{2}{c}{MSP} & \\multicolumn{2}{c}{Gate} & "
            "\\multicolumn{2}{c}{PAE} \\\\\n"
            "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\n"
            "Decoder & Rep. & Data & Correct & Wrong & Correct & Wrong & Correct & Wrong & Correct & Wrong \\\\\n"
            "\\midrule\n" + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pae", default="mon_noDT")
    ap.add_argument("--out", default=str(PAPER_RESULTS / "tables"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tex, st = main_table(args.pae)
    (out / "main_aurc.tex").write_text(tex, encoding="utf-8")
    print(f"PAE vs Gate: better in {st['wins']}/{st['n']}, significant in {st['sig']}")
    (out / "main_aurc_aug.tex").write_text(aug_table(args.pae), encoding="utf-8")
    (out / "mobile.tex").write_text(mobile_table(args.pae), encoding="utf-8")
    rep = replay_table(args.pae)
    if rep:
        (out / "p300_replay.tex").write_text(rep, encoding="utf-8")
    print("tables written to", out)


if __name__ == "__main__":
    main()
