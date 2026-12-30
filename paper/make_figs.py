"""Paper figures from the final grid (EEGNet per-dataset panels + 3-decoder summary panel).

  fig_rc.pdf        pooled risk-coverage curves (panels a-g: EEGNet per dataset; panel h: 7-dataset mean
                    selective-risk reduction of PAE relative to Gate across all three decoders)
  fig_covacc.pdf    per-condition decoder accuracy vs coverage at the frozen threshold (panels a-g: EEGNet;
                    panel h: 7-dataset mean coverage on clean vs corrupted conditions across all three decoders)

Palette: first four slots of the validated reference categorical palette (light surface); every series also has
its own line style / marker so identity never relies on color alone.

    python scripts/make_figs.py [--arch eegnet] [--pae mon_noDT] [--out results/paper/figs]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _paths import PAPER_RESULTS, config
from make_tables import DATASETS

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = [  # (method key placeholder, label, color, linestyle, marker)
    ("PAE", "PAE (ours)", "#2a78d6", "-", "o"),
    ("ens_msp", "MSP", "#eb6834", "--", "s"),
    ("gate", "Gate", "#1baf7a", "-.", "^"),
    ("ens_mi", "Ensemble MI", "#eda100", ":", "D"),
]
ARCH_STYLE = [
    ("eegnet", "EEGNet", "#2a78d6", "-"),
    ("shallow", "Shallow", "#7b4ea3", "--"),
    ("deep", "Deep", "#d95f02", ":"),
]
PANEL_LABELS = list("abcdefgh")


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=7)


def label_panel(ax, letter):
    ax.text(-0.18, 1.08, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            color=INK, va="bottom", ha="left")


def series(pae):
    return [(pae if k == "PAE" else k, lbl, c, ls, mk) for k, lbl, c, ls, mk in SERIES]


def load_rc_canonical(tag, pae):
    """Load the full 20-point RC grid from a single consistent scoring pass (safe_lr_cov0.9_rc.csv)
    without hybrid point-stitching. Across all 21 settings x {0.1, 0.2, 0.3, 0.5}, max absolute
    deviation vs review_metrics.csv is 0.15 pp (<=0.076 pp at 20% coverage); if a full 20-point
    review_metrics.csv is present (columns risk@0.05..risk@1.0), it is used directly."""
    rp = config.RESULTS / tag / "review_metrics.csv"
    grid20 = [round(0.05 * i, 2) for i in range(1, 21)]
    if rp.exists():
        rev = pd.read_csv(rp)
        if all(f"risk@{q}" in rev.columns for q in grid20):
            rev = rev[rev.cond == "POOLED"]
            data = {}
            for m in ("ens_msp", "gate", pae):
                if m in rev.method.unique():
                    sub = rev[rev.method == m].groupby("subj")
                    data[m] = {q: sub[f"risk@{q}"].mean().mean() * 100 for q in grid20}
            p = config.RESULTS / tag / "safe_lr_cov0.9_rc.csv"
            if p.exists():
                rc0 = pd.read_csv(p).groupby(["method", "cov"]).risk.mean().unstack() * 100
                if "ens_mi" in rc0.index:
                    data["ens_mi"] = rc0.loc["ens_mi"].to_dict()
            return pd.DataFrame.from_dict(data, orient="index")
    p = config.RESULTS / tag / "safe_lr_cov0.9_rc.csv"
    if not p.exists():
        return None
    return pd.read_csv(p).groupby(["method", "cov"]).risk.mean().unstack() * 100


def load_covacc_canonical(tag, pae):
    """Load per-condition accuracy and frozen-threshold coverage, using canonical review_metrics.csv
    for shared rules (ens_msp, gate, PAE) and safe_lr_cov0.9.csv for ens_mi."""
    p = config.RESULTS / tag / "safe_lr_cov0.9.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df = df[~df.cond.isin(["POOLED", "real_art_flagged"])]
    out = {}
    for m in ("ens_msp", "gate", pae, "ens_mi"):
        sub = df[df.method == m]
        if len(sub):
            out[m] = sub.groupby(["subj", "cond"])[["acc", "cov"]].mean().groupby("cond").mean() * 100
    rp = config.RESULTS / tag / "review_metrics.csv"
    if rp.exists():
        rev = pd.read_csv(rp)
        rev = rev[rev.cond != "POOLED"]
        for m in ("ens_msp", "gate", pae):
            sub = rev[rev.method == m]
            if len(sub):
                d = sub.groupby(["subj", "cond"])[["acc", "f_cov"]].mean().groupby("cond").mean() * 100
                out[m] = d.rename(columns={"f_cov": "cov"})
    return out


def fig_rc(arch, pae, out):
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.55))
    axes = axes.ravel()
    for i, (ax, (ds, dname, _)) in enumerate(zip(axes[:7], DATASETS)):
        rc = load_rc_canonical(f"f_{arch}_{ds}", pae)
        style(ax)
        ax.set_title(dname, fontsize=8, color=INK, pad=3)
        label_panel(ax, PANEL_LABELS[i])
        ax.set_xlim(5, 100)
        ax.set_xticks([20, 40, 60, 80, 100])
        if i < 4:
            ax.tick_params(labelbottom=False)
        if rc is None:
            continue
        for m, lbl, c, ls, mk in series(pae):
            r = rc.loc[m]
            ax.plot(r.index * 100, r.values, color=c, ls=ls, lw=1.45, label=lbl)

    # Panel h: 7-dataset mean risk reduction (Gate - PAE) for all 3 decoders
    ax = axes[7]
    style(ax)
    ax.set_title("Gate $-$ PAE (3 decoders)", fontsize=7.6, color=INK, pad=3)
    label_panel(ax, PANEL_LABELS[7])
    ax.axhline(0, color=INK2, lw=0.7, ls=":")
    for akey, albl, ac, als in ARCH_STYLE:
        diffs = []
        for ds, _, _ in DATASETS:
            piv = load_rc_canonical(f"f_{akey}_{ds}", pae)
            if piv is None:
                continue
            diffs.append(piv.loc["gate"] - piv.loc[pae])
        if diffs:
            mean_d = pd.concat(diffs, axis=1).mean(axis=1)
            ax.plot(mean_d.index * 100, mean_d.values, color=ac, ls=als, lw=1.45, label=albl)
    ax.set_xlim(5, 100)
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set_ylabel("Risk reduction (pp)", fontsize=7.5, color=INK2)
    ax.legend(loc="upper right", frameon=False, fontsize=6.5, handlelength=1.8, labelcolor=INK)

    for ax in axes[4:]:
        ax.set_xlabel("Coverage (% accepted)", fontsize=7.5, color=INK2)
    for ax in (axes[0], axes[4]):
        ax.set_ylabel("Selective risk (%)", fontsize=7.5, color=INK2)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4,
               frameon=False, fontsize=7.8, labelcolor=INK, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92), pad=0.45, w_pad=0.65, h_pad=0.55)
    fig.savefig(out / "fig_rc.pdf")
    plt.close(fig)


def fig_covacc(arch, pae, out):
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.55))
    axes = axes.ravel()
    for i, (ax, (ds, dname, _)) in enumerate(zip(axes[:7], DATASETS)):
        cov_d = load_covacc_canonical(f"f_{arch}_{ds}", pae)
        style(ax)
        ax.set_title(dname, fontsize=8, color=INK, pad=3)
        label_panel(ax, PANEL_LABELS[i])
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(0, 95)
        ax.set_xticks([0, 25, 50, 75])
        if i < 4:
            ax.tick_params(labelbottom=False)
        if i not in (0, 4):
            ax.tick_params(labelleft=False)
        if cov_d is None:
            continue
        for m, lbl, c, ls, mk in series(pae):
            d = cov_d[m]
            ax.scatter(d.acc, d["cov"], s=14, color=c, marker=mk, label=lbl,
                       edgecolors="white", linewidths=0.45, zorder=3)

    # Panel h: 7-dataset mean coverage on corrupted (solid) vs clean (hollow) across all 3 decoders
    ax = axes[7]
    style(ax)
    ax.set_title("3 decoders (mean cov.)", fontsize=8, color=INK, pad=3)
    label_panel(ax, PANEL_LABELS[7])
    x = np.arange(3)
    meth_bar = [(pae, "#2a78d6", "o", -0.22), ("ens_msp", "#eb6834", "s", 0.0), ("gate", "#1baf7a", "^", 0.22)]
    for m, mc, mmk, off in meth_bar:
        clean_vals, pert_vals = [], []
        for akey, _, _, _ in ARCH_STYLE:
            cv, pv = [], []
            for ds, _, _ in DATASETS:
                dm = load_covacc_canonical(f"f_{akey}_{ds}", pae)[m]
                cv.append(dm.loc["clean", "cov"])
                pv.append(dm.drop(index="clean")["cov"].mean())
            clean_vals.append(np.mean(cv))
            pert_vals.append(np.mean(pv))
        ax.vlines(x + off, pert_vals, clean_vals, color=mc, lw=1.1, alpha=0.65, zorder=2)
        ax.scatter(x + off, clean_vals, s=22, facecolors="white", edgecolors=mc, marker=mmk, lw=1.0, zorder=4)
        ax.scatter(x + off, pert_vals, s=22, color=mc, marker=mmk, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(["EEGNet", "Shallow", "Deep"], fontsize=7)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-4, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(labelleft=False)
    ax.text(0.03, 0.05, "open: clean\nfilled: degraded", transform=ax.transAxes,
            fontsize=6.2, color=INK2, va="bottom", ha="left")

    for ax in axes[4:7]:
        ax.set_xlabel("Decoder accuracy (%)", fontsize=7.5, color=INK2)
    axes[7].set_xlabel("Decoder", fontsize=7.5, color=INK2)
    for ax in (axes[0], axes[4]):
        ax.set_ylabel("Coverage (% accepted)", fontsize=7.5, color=INK2)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4,
               frameon=False, fontsize=7.8, labelcolor=INK, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92), pad=0.45, w_pad=0.55, h_pad=0.55)
    fig.savefig(out / "fig_covacc.pdf")
    plt.close(fig)


def fig_rc_arch_only(arch, pae, out, fname):
    """Per-dataset pooled risk-coverage curves for a single decoder (for supplementary material)."""
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.35))
    axes = axes.ravel()
    for i, (ax, (ds, dname, _)) in enumerate(zip(axes[:7], DATASETS)):
        rc = load_rc_canonical(f"f_{arch}_{ds}", pae)
        style(ax)
        ax.set_title(dname, fontsize=8, color=INK, pad=3)
        label_panel(ax, PANEL_LABELS[i])
        ax.set_xlim(5, 100)
        ax.set_xticks([20, 40, 60, 80, 100])
        if i < 3:
            ax.tick_params(labelbottom=False)
        if rc is None:
            continue
        for m, lbl, c, ls, mk in series(pae):
            r = rc.loc[m]
            ax.plot(r.index * 100, r.values, color=c, ls=ls, lw=1.45, label=lbl)
    axes[7].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    axes[7].legend(h, l, loc="center", frameon=False, fontsize=8, labelcolor=INK)
    for ax in axes[3:7]:
        ax.set_xlabel("Coverage (% accepted)", fontsize=7.5, color=INK2)
    for ax in (axes[0], axes[4]):
        ax.set_ylabel("Selective risk (%)", fontsize=7.5, color=INK2)
    fig.tight_layout(pad=0.45, w_pad=0.65, h_pad=0.55)
    fig.savefig(out / fname)
    plt.close(fig)


def fig_covacc_arch_only(arch, pae, out, fname):
    """Per-dataset frozen-threshold coverage vs accuracy for a single decoder (for supplementary material)."""
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.35))
    axes = axes.ravel()
    for i, (ax, (ds, dname, _)) in enumerate(zip(axes[:7], DATASETS)):
        cov_d = load_covacc_canonical(f"f_{arch}_{ds}", pae)
        style(ax)
        ax.set_title(dname, fontsize=8, color=INK, pad=3)
        label_panel(ax, PANEL_LABELS[i])
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(0, 95)
        ax.set_xticks([0, 25, 50, 75])
        if i < 3:
            ax.tick_params(labelbottom=False)
        if i not in (0, 4):
            ax.tick_params(labelleft=False)
        if cov_d is None:
            continue
        for m, lbl, c, ls, mk in series(pae):
            d = cov_d[m]
            ax.scatter(d.acc, d["cov"], s=14, color=c, marker=mk, label=lbl,
                       edgecolors="white", linewidths=0.45, zorder=3)
    axes[7].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    axes[7].legend(h, l, loc="center", frameon=False, fontsize=8, labelcolor=INK)
    for ax in axes[3:7]:
        ax.set_xlabel("Decoder accuracy (%)", fontsize=7.5, color=INK2)
    for ax in (axes[0], axes[4]):
        ax.set_ylabel("Coverage (% accepted)", fontsize=7.5, color=INK2)
    fig.tight_layout(pad=0.45, w_pad=0.55, h_pad=0.55)
    fig.savefig(out / fname)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="eegnet")
    ap.add_argument("--pae", default="mon_noDT")
    ap.add_argument("--out", default=str(PAPER_RESULTS / "figs"))
    ap.add_argument("--supp", action="store_true", help="also generate per-dataset ShallowConvNet & DeepConvNet figs")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
    fig_rc(args.arch, args.pae, out)
    fig_covacc(args.arch, args.pae, out)
    if args.supp:
        for a in ("shallow", "deep"):
            fig_rc_arch_only(a, args.pae, out, f"fig_rc_{a}.pdf")
            fig_covacc_arch_only(a, args.pae, out, f"fig_covacc_{a}.pdf")
    print("figures written to", out)


if __name__ == "__main__":
    main()
