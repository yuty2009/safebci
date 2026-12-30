"""LaTeX tables for the supplementary material (latex_v1/supplement.tex), from results/<tag>/review_metrics.csv,
results/review_new.csv and results/<tag>/p300_replay.csv.

  supp_ops.tex       per setting: selective risk at 20 % coverage, WCR at CCR = 10 %, coverage at risk <= 20 %
  supp_summary.tex   all retrospective operating points and reweighted AURCs: counts and cluster-bootstrap CIs
  supp_controls.tex  per setting AURC: PAE vs perturbation detector, two-feature monitor, no MC dropout, no exposure
  supp_calib.tex     per setting: calibration of the PAE score for ensemble errors
  supp_p300.tex      P300 grouping / gap / natural-ratio variants
  supp_p300cls.tex   P300 natural ratio: composition of the accepted epoch decisions at the frozen threshold
  supp_gauss.tex     Gaussian control generator vs procedural generator (EEGNet)
  supp_replay.tex    P300-Won2022 character-level replay

Marks: * = PAE significantly better than that rule, + = significantly worse (subject-level Wilcoxon, p < 0.05,
uncorrected). Every comparison uses the subjects for which all rules in the row reach the operating point.

    python scripts/make_supp.py [--out results/paper/supp_tables]
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from _paths import PAPER_RESULTS, config

warnings.filterwarnings("ignore")
R = config.RESULTS
DATASETS = [("2a", "MI-IV2a"), ("2b", "MI-IV2b"), ("obmi", "MI-OpenBMI"), ("bench", "SSVEP-Bench"),
            ("mssvep", "SSVEP-Mobile"), ("won", "P300-Won2022"), ("merp", "P300-MobileERP")]
ARCHS = [("eegnet", "EEGNet"), ("shallow", "Shallow"), ("deep", "Deep")]
PAE = "mon_noDT"
HIGHER = {"err_auroc", "cov@risk<=0.2"}


def load(tag):
    p = R / tag / "review_metrics.csv"
    return pd.read_csv(p) if p.exists() else None


def subj_table(d, metric, methods, cond="POOLED"):
    return d[d.cond == cond].groupby(["subj", "method"])[metric].mean().unstack()[methods].dropna() * 100


def mark(x, m, metric, fmt=".1f"):
    """Value of rule m with a mark for a significant PAE difference."""
    dd = x[PAE] - x[m]
    s = f"{x[m].mean():{fmt}}"
    if len(dd) > 5 and (dd != 0).any() and wilcoxon(dd).pvalue < 0.05:
        better = dd.mean() > 0 if metric in HIGHER else dd.mean() < 0
        s += "$^{*}$" if better else "$^{+}$"
    return s


def rows_per_setting(fn):
    lines = []
    for ds, dname in DATASETS:
        for ai, (arch, aname) in enumerate(ARCHS):
            d = load(f"f_{arch}_{ds}")
            if d is None:
                continue
            first = f"\\multirow{{3}}{{*}}{{{dname}}}" if ai == 0 else ""
            lines.append(f"{first} & {aname} & " + " & ".join(fn(d)) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    return lines


def table(caption, label, colspec, head, lines, star=False):
    env = "table*" if star else "table"
    return "\n".join([f"\\begin{{{env}}}[!htbp]", "\\centering", "\\footnotesize", f"\\caption{{{caption}}}",
                      f"\\label{{{label}}}", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", *head, "\\midrule",
                      *lines, "\\end{tabular}", f"\\end{{{env}}}", ""])


def ops_table():
    ms = ["ens_msp", "gate", PAE]

    def fn(d):
        cells = []
        for metric in ["risk@0.2", "wcr@ccr=0.1", "cov@risk<=0.2"]:
            x = subj_table(d, metric, ms)
            fmt = ".3f" if (metric == "cov@risk<=0.2" and max(x[m].mean() for m in ms) < 0.05) else ".1f"
            cells += [mark(x, "ens_msp", metric, fmt), mark(x, "gate", metric, fmt), f"{x[PAE].mean():{fmt}}"]
        return cells

    head = ["& & \\multicolumn{3}{c}{Risk at 20\\% coverage $\\downarrow$} & \\multicolumn{3}{c}{WCR at CCR $=10\\%$ "
            "$\\downarrow$} & \\multicolumn{3}{c}{Coverage at risk $\\le20\\%$ $\\uparrow$} \\\\",
            "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}",
            "Dataset & Decoder & MSP & Gate & PAE & MSP & Gate & PAE & MSP & Gate & PAE \\\\"]
    return table("Matched operating points per setting (pooled test data, \\%). The operating points are found "
                 "retrospectively with the test labels and compare how well the rules rank errors. $^{*}$/$^{+}$: PAE "
                 "significantly better/worse than that rule (subject-level Wilcoxon, $p<0.05$, uncorrected).",
                 "tab:s_ops", "llccccccccc", head, rows_per_setting(fn), star=True)


def cluster_ci(diff, ds, rng, B=5000):
    diff, ds = np.asarray(diff), np.asarray(ds)
    u = np.unique(ds)
    groups = [diff[ds == k] for k in u]
    b = [np.concatenate([groups[i] for i in rng.integers(0, len(u), len(u))]).mean() for _ in range(B)]
    return diff.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def summary_table():
    ops = [("aurc", "AURC"), ("aurc_fam", "AURC, families equally weighted"),
           ("aurc_clean50", "AURC, clean reweighted to 50\\%"), ("aurc_clean80", "AURC, clean reweighted to 80\\%"),
           ("risk@0.1", "Risk at 10\\% coverage"), ("risk@0.2", "Risk at 20\\% coverage"),
           ("risk@0.3", "Risk at 30\\% coverage"), ("risk@0.5", "Risk at 50\\% coverage"),
           ("wcr@ccr=0.05", "WCR at CCR $=5\\%$"), ("wcr@ccr=0.1", "WCR at CCR $=10\\%$"),
           ("wcr@ccr=0.2", "WCR at CCR $=20\\%$"), ("wcr@ccr=0.3", "WCR at CCR $=30\\%$"),
           ("cov@risk<=0.2", "Coverage at risk $\\le20\\%$ $\\uparrow$"), ("err_auroc", "Error AUROC $\\uparrow$")]
    rng = np.random.default_rng(0)
    data = {(a, ds): load(f"f_{a}_{ds}") for a, _ in ARCHS for ds, _ in DATASETS}
    lines = []
    for metric, name in ops:
        cells = []
        for vs in ["ens_msp", "gate"]:
            r = []
            for (a, ds), d in data.items():
                if d is None or metric not in d:
                    continue
                x = subj_table(d, metric, [PAE, vs])
                if len(x) < 6:
                    continue
                dd = x[PAE] - x[vs]
                p = wilcoxon(dd).pvalue if (dd != 0).any() else 1.0
                sign = 1 if metric in HIGHER else -1
                r.append(dict(ds=ds, diff=dd.mean(), better=sign * dd.mean() > 0,
                              sb=(sign * dd.mean() > 0) & (p < 0.05), sw=(sign * dd.mean() < 0) & (p < 0.05)))
            r = pd.DataFrame(r)
            m, lo, hi = cluster_ci(r["diff"], r.ds, np.random.default_rng(0))
            cells += [f"{r.better.sum()}/{len(r)}", f"{r.sb.sum()}", f"{r.sw.sum()}",
                      f"${m:+.2f}$ [${lo:+.2f}$, ${hi:+.2f}$]"]
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    head = ["& \\multicolumn{4}{c}{PAE vs MSP} & \\multicolumn{4}{c}{PAE vs Gate} \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
            "Metric & Better & Sig. & Sig. worse & Mean diff. [95\\% CI] & Better & Sig. & Sig. worse & "
            "Mean diff. [95\\% CI] \\\\"]
    return table("Summary over the 21 settings of standard decoders. Better: settings in which PAE has the better "
                 "mean; Sig./Sig. worse: significantly better/worse (subject-level Wilcoxon, $p<0.05$). Mean "
                 "difference PAE minus rule in percentage points with a cluster-bootstrap CI that resamples datasets. "
                 "Lower is better except where marked $\\uparrow$.", "tab:s_summary", "lcccccccc", head, lines,
                 star=True)


def controls_table():
    ms = ["mon_pert", "mon_2s", "mon_noMC", "mon_clean", PAE]

    def fn(d):
        x = subj_table(d, "aurc", ms)
        return [mark(x, m, "aurc") for m in ms[:-1]] + [f"{x[PAE].mean():.1f}"]

    head = ["Dataset & Decoder & Perturb. det. & Two features & No MC dropout & No exposure & PAE \\\\"]
    return table("Pooled AURC (\\%) of PAE and of control monitors. Perturbation detector: same features and exposure "
                 "data, trained to detect corruption instead of decoder errors. Two features: $1-$MSP and the "
                 "Riemannian distance. $^{*}$/$^{+}$ as in Table~\\ref{tab:s_ops}.", "tab:s_controls", "llccccc", head,
                 rows_per_setting(fn))


def calib_table():
    def fn(d):
        x = d[(d.cond == "POOLED") & (d.method == PAE)]
        return [f"{100 * x.ens_err.mean():.1f}", f"{100 * x.mean_single_err.mean():.1f}", f"{x.brier.mean():.3f}",
                f"{x.ece.mean():.3f}", f"{1 - x.brier.mean() / x.brier_const_meta.mean():.3f}",
                f"{1 - x.brier.mean() / x.brier_const.mean():.3f}"]

    head = ["& & \\multicolumn{2}{c}{Error rate (\\%)} & & & \\multicolumn{2}{c}{Brier skill} \\\\",
            "\\cmidrule(lr){3-4}\\cmidrule(lr){7-8}",
            "Dataset & Decoder & Ensemble & Single & Brier & ECE & vs meta rate & vs test rate \\\\"]
    return table("The PAE score as a surrogate for ensemble errors (pooled test data). Single: mean error rate of the "
                 "$K$ member decoders. Brier skill relative to a constant forecast at the error rate of the meta data "
                 "(available at deployment) and at the test error rate itself (an oracle).", "tab:s_calib",
                 "llcccccc", head, rows_per_setting(fn))


def p300_tables():
    p = R / "review_new.csv"
    if not p.exists():
        return "", ""
    df = pd.read_csv(p).drop_duplicates("tag").set_index("tag")
    variants = [("won", "", "epochs, balanced"), ("won", "_blk", "blocks, balanced"),
                ("won", "_blkg", "blocks + gap, balanced"), ("won", "_blknat", "blocks, natural"),
                ("won", "_blkgnat", "blocks + gap, natural"), ("merp", "", "epochs, balanced"),
                ("merp", "_blk", "blocks, balanced"), ("merp", "_blknat", "blocks, natural")]
    star = lambda v, pv, d: f"{v:.1f}" + ("" if not pv < 0.05 else ("$^{*}$" if d < 0 else "$^{+}$"))
    lines = []
    for ds, dname in [("won", "P300-Won2022"), ("merp", "P300-MobileERP")]:
        for arch, aname in ARCHS:
            vs = [(s, n) for d_, s, n in variants if d_ == ds and f"f_{arch}_{ds}{s}" in df.index]
            for i, (s, n) in enumerate(vs):
                r = df.loc[f"f_{arch}_{ds}{s}"]
                first = f"{dname}, {aname}" if i == 0 else ""
                lines.append(f"{first} & {n} & {r.acc:.1f} & {star(r.MSP, r.pMSP, r.dMSP)} & "
                             f"{star(r.Gate, r.pGate, r.dGate)} & {r.PAE:.1f} & "
                             f"{star(r.wcr_MSP, r.pwMSP, r.dwMSP)} & {star(r.wcr_Gate, r.pwGate, r.dwGate)} & "
                             f"{r.wcr_PAE:.1f} \\\\")
            lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    head = ["& & & \\multicolumn{3}{c}{Pooled AURC} & \\multicolumn{3}{c}{WCR at CCR $=10\\%$} \\\\",
            "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}",
            "Setting & Grouping, test ratio & Acc & MSP & Gate & PAE & MSP & Gate & PAE \\\\"]
    t1 = table("P300 protocol variants (\\%). Grouping of the calibration epochs for all splits: individual epochs "
               "(main results), 20 contiguous time blocks, or blocks with the first five epochs of each block removed "
               "(gap; P300-Won2022 only, whose stimulus onset asynchrony is shorter than the epoch). Test ratio: "
               "balanced by subsampling non-targets (main results), or the natural target/non-target ratio. Acc: "
               "clean balanced accuracy (balanced) or accuracy (natural). $^{*}$/$^{+}$ as in Table~\\ref{tab:s_ops}.",
               "tab:s_p300", "llccccccc", head, lines, star=True)

    lines = []
    for tag_fmt, dname in [("f_{}_won_blkgnat", "P300-Won2022"), ("f_{}_merp_blknat", "P300-MobileERP")]:
        for arch, aname in ARCHS:
            d = load(tag_fmt.format(arch))
            if d is None or "f_hit" not in d:
                continue
            d = d[d.cond != "POOLED"].assign(
                grp=lambda t: np.where(t.cond == "clean", "clean", "degraded"),
                f_acc_tfrac=lambda t: np.where(t.f_cov > 0, t.f_acc_tfrac, np.nan),
            )
            for gi, grp in enumerate(["clean", "degraded"]):
                x = 100 * d[d.grp == grp].groupby(["subj", "method"])[
                    ["f_cov", "f_hit", "f_fa", "f_acc_tfrac"]].mean().groupby("method").mean()
                cells = []
                for m in ["ens_msp", "gate", PAE]:
                    cells += [f"{x.loc[m, 'f_cov']:.1f}", f"{x.loc[m, 'f_hit']:.1f}", f"{x.loc[m, 'f_fa']:.1f}",
                              f"{x.loc[m, 'f_acc_tfrac']:.1f}"]
                lines.append(f"{dname + ', ' + aname if gi == 0 else ''} & {grp} & " + " & ".join(cells) + " \\\\")
    if not lines:
        return t1, ""
    lines.append("\\bottomrule")
    head = ["& & \\multicolumn{4}{c}{MSP} & \\multicolumn{4}{c}{Gate} & \\multicolumn{4}{c}{PAE} \\\\",
            "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\\cmidrule(lr){11-14}",
            "Setting & Data & Cov & Hit & FA & Tgt & Cov & Hit & FA & Tgt & Cov & Hit & FA & Tgt \\\\"]
    t2 = table("P300 with the natural target ratio: accepted epoch decisions at the threshold frozen on calibration "
               "data (\\%; degraded: mean over the corrupted conditions of P300-Won2022 or the walking and running "
               "conditions of P300-MobileERP). Cov: accepted epochs; Hit: targets accepted and classified as "
               "target, per target; FA: non-targets accepted and classified as target, per non-target; Tgt: share of "
               "targets among the accepted epochs.", "tab:s_p300cls", "llcccccccccccc", head, lines, star=True)
    return t1, t2


def gauss_table():
    lines = []
    for ds, dname in DATASETS:
        a, b = load(f"f_eegnet_{ds}_gauss"), load(f"f_eegnet_{ds}")
        if a is None or b is None:
            continue
        x = subj_table(a, "aurc", ["ens_msp", "gate", PAE])
        y = subj_table(b, "aurc", [PAE]).loc[x.index]
        dd = x[PAE] - y[PAE]
        p = wilcoxon(dd).pvalue
        lines.append(f"{dname} & {x.ens_msp.mean():.1f} & {x.gate.mean():.1f} & {y[PAE].mean():.1f} & "
                     f"{x[PAE].mean():.1f} & ${dd.mean():+.2f}$ & {p:.3g} \\\\")
    lines.append("\\bottomrule")
    head = ["Dataset & MSP & Gate & PAE (procedural) & PAE (Gaussian) & Diff. & $p$ \\\\"]
    return table("Control generator (EEGNet, pooled AURC, \\%): PAE trained with exposure to white Gaussian noise and "
                 "global amplitude scaling instead of the procedural generator. Diff.: Gaussian minus procedural "
                 "(positive = control worse); $p$: subject-level Wilcoxon.", "tab:s_gauss", "lcccccc", head, lines)


def replay_table():
    lines = []
    for arch, aname in ARCHS:
        tag = f"f_{arch}_won_blkgnat"
        p = R / tag / "p300_replay.csv"
        if not p.exists():
            tag = f"f_{arch}_won_blknat"
            p = R / tag / "p300_replay.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d["grp"] = np.where(d.cond == "clean", "clean", "corrupted")
        first = True
        for n in [5, 15]:
            for grp in ["clean", "corrupted"]:
                x = d[(d.n_rep == n) & (d.grp == grp)].groupby(["rule", "subj"])[
                    ["issued", "correct", "wrong", "acc_issued"]].mean().groupby("rule").mean() * 100
                cells = []
                for rule in ["none", "ens_msp", "gate", PAE]:
                    cells += [f"{x.loc[rule, 'correct']:.1f}", f"{x.loc[rule, 'wrong']:.1f}"]
                lines.append(f"{aname if first else ''} & {n} & {grp} & " + " & ".join(cells) + " \\\\")
                first = False
        lines.append("\\midrule")
    if not lines:
        return ""
    lines[-1] = "\\bottomrule"
    head = ["& & & \\multicolumn{2}{c}{No rejection} & \\multicolumn{2}{c}{MSP} & \\multicolumn{2}{c}{Gate} & "
            "\\multicolumn{2}{c}{PAE} \\\\",
            "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}",
            "Decoder & Rep. & Data & Correct & Wrong & Correct & Wrong & Correct & Wrong & Correct & Wrong \\\\"]
    return table("Character-level replay of the P300-Won2022 online runs (\\% of all characters; the remainder is "
                 "withheld). Epochs rejected at the frozen threshold are not used as evidence; a character is withheld "
                 "if fewer than half of its epochs, or none of a row or column group, are accepted. Rep.: stimulus "
                 "repetitions used; corrupted: mean over the 17 controlled test conditions.", "tab:s_replay",
                 "lllcccccccc", head, lines, star=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PAPER_RESULTS / "supp_tables"))
    args = ap.parse_args()
    out = __import__("pathlib").Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    p300, p300cls = p300_tables()
    for name, tex in [("supp_ops", ops_table()), ("supp_summary", summary_table()), ("supp_controls", controls_table()),
                      ("supp_calib", calib_table()), ("supp_p300", p300), ("supp_p300cls", p300cls),
                      ("supp_gauss", gauss_table()), ("supp_replay", replay_table())]:
        if tex:
            (out / f"{name}.tex").write_text(tex, encoding="utf-8")
            print("wrote", out / f"{name}.tex")


if __name__ == "__main__":
    main()
