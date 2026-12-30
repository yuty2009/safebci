"""Signal-level interpretability figure: representative EEG trials and linear PAE monitor feature-group
contributions comparing PAE, MSP, and Gate across three artifact regimes.

  a) MI-IV2a, EMG 0 dB (s1, trial 32): wrongly decoded with MSP=1.00; MSP accepts, PAE rejects.
  b) MI-IV2a, Electrode pop 50 uV (s1, trial 62): correctly decoded; Gate rejects, PAE accepts.
  c) SSVEP-Mobile, Running 2.0 m/s (s8, trial 8): wrongly decoded with MSP=1.00; MSP accepts, PAE rejects.

    python scripts/make_case_fig.py [--out results/paper/figs]
"""
import argparse
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _paths import PAPER_RESULTS, config
from safebci.data import perturb
from safebci.data.datasets import load_bciiv2a, load_mobile_ssvep
from safebci.data.protocol import get_data
from safebci.monitor.scoring import FEAT_ALL, all_scores, cond_x, fit_monitor, load, meta_xy

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C_CLEAN, C_ART = "#1b62b8", "#eb6b17"
C_POS, C_NEG = "#c83e3b", "#2a78d6"

col = {n: i for i, n in enumerate(FEAT_ALL)}
noDT_names = [n for n in FEAT_ALL if not n.startswith(("dsq", "tta"))]
noDT_cols = [col[n] for n in noDT_names]
GRP_ORDER = [
    ("Confidence & MI (6)", ["msp", "ent", "margin", "maxlogit", "energy", "mi"]),
    ("Feature dist. (2)", ["maha", "fnorm"]),
    ("Signal quality (9)", ["lv_max", "lv_min", "lv_mean", "ptp", "kurt", "ll", "lowr", "highr", "riem"]),
]
GRP_IDX = [(lbl, [noDT_names.index(n) for n in ns]) for lbl, ns in GRP_ORDER]


def fit_loso(data, subj, seed=0):
    others = [v for (s, sd), v in data.items() if s != subj and sd == seed]
    Xo = np.concatenate([meta_xy(r)[0] for r in others])
    yo = np.concatenate([meta_xy(r)[1] for r in others])
    return fit_monitor(Xo, yo, "lr", noDT_cols)


def group_contribs(mon, rec, cond, idx):
    sc = mon.named_steps["standardscaler"]
    w = mon.named_steps["logisticregression"].coef_[0]
    Xk = cond_x(rec, cond)[:, idx, :][:, noDT_cols]
    C = (sc.transform(np.clip(Xk, -20.0, 20.0)) * w[None, :]).mean(0)
    return [(lbl, float(C[ix].sum())) for lbl, ix in GRP_IDX]


def build_cases():
    # --- MI-IV2a s1 seed 0 ---
    D2a = get_data("bciiv2a", 1)
    ch2a = list(load_bciiv2a(1)["ch_names"])
    perturb.BAND = D2a["band"]
    X_cl = D2a["XE"]
    X_emg = perturb.apply(X_cl, "emg", 0, np.random.default_rng([0, 1, zlib.crc32("emg_0dB".encode())]), D2a["ctx"])
    X_pop = perturb.apply(X_cl, "pop", 50, np.random.default_rng([0, 1, zlib.crc32("pop_50uV".encode())]), D2a["ctx"])

    d2a = load("f_eegnet_2a")
    rec2a = d2a[(1, 0)]
    mon2a = fit_loso(d2a, 1, 0)
    S2a = all_scores(rec2a, {"pae": (mon2a, noDT_cols)})
    tp2, tg2, tm2 = (np.quantile(S2a["cal"][k], 0.9) for k in ("pae", "gate", "ens_msp"))

    # Case a: EMG 0 dB, trial 32 (CP2, CPz, FC3 - perturbed channels)
    i_a = 32
    chs_a = [16, 15, 1]
    case_a = dict(
        letter="a",
        title="MI-IV2a: EMG 0 dB (wrong)",
        t=np.arange(X_cl.shape[2]) / config.SFREQ,
        x_ref=X_cl[i_a, chs_a],
        x_sig=X_emg[i_a, chs_a],
        ch_names=[ch2a[c] for c in chs_a],
        scale_uv=50.0,
        contribs=group_contribs(mon2a, rec2a, "emg_0dB", i_a),
        status=f"MSP={1-S2a['emg_0dB']['ens_msp'][i_a]:.2f} (acc.) | Gate={S2a['emg_0dB']['gate'][i_a]:.1f} (rej.)\n"
               f"PAE={S2a['emg_0dB']['pae'][i_a]:.2f} > {tp2:.2f} (abstain)",
        outcome_col=C_NEG,
    )

    # Case b: Electrode pop 50 uV, trial 62 (C3 popped + Cz, C4 clean neighbors)
    i_b = 62
    chs_b = [7, 9, 11]
    case_b = dict(
        letter="b",
        title="MI-IV2a: Pop 50 $\\mu$V (correct)",
        t=np.arange(X_cl.shape[2]) / config.SFREQ,
        x_ref=X_cl[i_b, chs_b],
        x_sig=X_pop[i_b, chs_b],
        ch_names=[ch2a[c] for c in chs_b],
        scale_uv=25.0,
        contribs=group_contribs(mon2a, rec2a, "pop_50uV", i_b),
        status=f"MSP={1-S2a['pop_50uV']['ens_msp'][i_b]:.2f} (acc.) | Gate={S2a['pop_50uV']['gate'][i_b]:.1f} > {tg2:.1f} (rej.)\n"
               f"PAE={S2a['pop_50uV']['pae'][i_b]:.2f} $\\leq$ {tp2:.2f} (issue)",
        outcome_col="#1baf7a",
    )

    # --- SSVEP-Mobile s8 seed 0 ---
    Dm = get_data("mobile_ssvep", 8)
    chm = list(load_mobile_ssvep(8)["ch_names"])
    dm = load("f_eegnet_mssvep")
    recm = dm[(8, 0)]
    monm = fit_loso(dm, 8, 0)
    Sm = all_scores(recm, {"pae": (monm, noDT_cols)})
    tpm, tgm, tmm = (np.quantile(Sm["cal"][k], 0.9) for k in ("pae", "gate", "ens_msp"))

    i_c = 8
    X_run = Dm["natural"]["run2.0"][0][i_c]
    X_std = Dm["XE"][0]  # standing reference trial for visual amplitude comparison
    # Pick 3 occipital / high-amplitude channels (O1, Oz, O2 if present, else top-3)
    want = [c for c in ("O1", "Oz", "O2") if c in chm]
    chs_c = [chm.index(c) for c in want] if len(want) == 3 else list(np.argsort(-np.abs(X_run).max(1))[:3])
    case_c = dict(
        letter="c",
        title="SSVEP-Mobile: Run (wrong)",
        t=np.arange(X_run.shape[1]) / config.SFREQ,
        x_ref=X_std[chs_c],
        x_sig=X_run[chs_c],
        ch_names=[chm[c] for c in chs_c],
        scale_uv=50.0,
        contribs=group_contribs(monm, recm, "run2.0", i_c),
        status=f"MSP={1-Sm['run2.0']['ens_msp'][i_c]:.2f} (acc.) | Gate={Sm['run2.0']['gate'][i_c]:.1f} (rej.)\n"
               f"PAE={Sm['run2.0']['pae'][i_c]:.2f} > {tpm:.2f} (abstain)",
        outcome_col=C_NEG,
    )
    return [case_a, case_b, case_c]


def plot_cases(cases, out):
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.25),
                             gridspec_kw={"height_ratios": [1.55, 1.0]})
    for col_i, c in enumerate(cases):
        # Top: 3 EEG channels
        ax = axes[0, col_i]
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(INK2)
        ax.tick_params(axis="x", colors=INK2, labelsize=7)
        ax.set_yticks([])

        traces = np.concatenate([c["x_ref"], c["x_sig"]], axis=0)
        peak = float(np.max(np.abs(traces)))
        step = max(c["scale_uv"] * 2.2, peak * 2.1)
        offsets = [step * (2 - k) for k in range(3)]
        for k, off in enumerate(offsets):
            ax.plot(c["t"], c["x_sig"][k] + off, color=C_ART, lw=0.80, alpha=0.88, zorder=2,
                    label="Test trial" if (col_i == 0 and k == 0) else None)
            ax.plot(c["t"], c["x_ref"][k] + off, color=C_CLEAN, lw=0.72, alpha=0.92, zorder=3,
                    label="Clean / standing ref." if (col_i == 0 and k == 0) else None)
            ax.text(-0.02, off, c["ch_names"][k], transform=ax.get_yaxis_transform(),
                    fontsize=6.8, color=INK2, va="center", ha="right")

        # Scale bar cleanly below the bottom trace (no overlap with waveforms)
        t_bar = c["t"][-1] * 0.99
        y_min_sig = float(traces.min())
        y_max_sig = float(traces.max())
        y0 = min(offsets[-1] - step * 0.72, y_min_sig - c["scale_uv"] * 1.15)
        ax.plot([t_bar, t_bar], [y0, y0 + c["scale_uv"]], color=INK, lw=1.2, clip_on=False)
        ax.text(t_bar - c["t"][-1] * 0.03, y0 + c["scale_uv"] * 0.5, f"{int(c['scale_uv'])} $\\mu$V",
                fontsize=6.3, color=INK, va="center", ha="right")

        ax.set_xlim(0, c["t"][-1])
        ax.set_ylim(y0 - 0.12 * step, offsets[0] + y_max_sig + 0.12 * step)
        ax.set_xlabel("Time (s)", fontsize=7.2, color=INK2, labelpad=1.5)
        ax.set_title(c["title"], fontsize=7.8, color=INK, pad=4)
        ax.text(-0.14, 1.06, c["letter"], transform=ax.transAxes, fontsize=9,
                fontweight="bold", color=INK, va="bottom", ha="left")

        # Bottom: linear monitor feature-group contributions
        axb = axes[1, col_i]
        axb.grid(True, axis="x", color=GRID, lw=0.6)
        axb.set_axisbelow(True)
        for s in ("top", "right"):
            axb.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            axb.spines[s].set_color(INK2)
        axb.tick_params(colors=INK2, labelsize=6.8)
        labels = [g for g, _ in c["contribs"]][::-1]
        vals = [v for _, v in c["contribs"]][::-1]
        colors = [C_POS if v > 0 else C_NEG for v in vals]
        y = np.arange(len(labels))
        axb.barh(y, vals, height=0.58, color=colors, edgecolor="none", alpha=0.88)
        axb.axvline(0, color=INK, lw=0.7)
        axb.set_yticks(y)
        if col_i == 0:
            axb.set_yticklabels(labels, fontsize=6.8, color=INK)
        else:
            axb.set_yticklabels([])
        axb.set_xlim(-1.4, 2.55)
        axb.set_xticks([-1, 0, 1, 2])
        axb.set_xlabel("Mean member-logit contribution", fontsize=7.0, color=INK2, labelpad=1.5)
        axb.text(0.5, 1.04, c["status"], transform=axb.transAxes, fontsize=6.4,
                 color=INK, va="bottom", ha="center", linespacing=1.18)

    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2,
               frameon=False, fontsize=7.5, labelcolor=INK)
    fig.tight_layout(rect=(0.02, 0, 0.985, 0.93), pad=0.45, w_pad=0.9, h_pad=1.05)
    fig.savefig(out / "fig_cases.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PAPER_RESULTS / "figs"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
    cases = build_cases()
    for c in cases:
        print(c["letter"], c["title"], "->", c["contribs"], "|", c["status"].replace("\n", " ; "))
    plot_cases(cases, out)
    print("figure written to", out / "fig_cases.pdf")


if __name__ == "__main__":
    main()
