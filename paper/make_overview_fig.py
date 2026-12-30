"""Clean, high-legibility vector overview schematic for Fig. 1 (PAE training and deployment).

Minimal text (8-9.5 pt at 7.16 in IEEE double-column width), real MI-IV2a EEG traces, and unified palette
matching Figs. 2-4.

    python scripts/make_overview_fig.py [--out results/paper/figs]
"""
import argparse
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np

from _paths import PAPER_RESULTS
from safebci.data import artgen, perturb
from safebci.data.protocol import get_data

INK = "#111111"
INK2 = "#484845"
LINE = "#30302e"
BLUE = "#2a78d6"
BLUE_BG = "#eaf3fc"
ORANGE = "#d95f02"
ORANGE_BG = "#fdf1e6"
GREY_BG = "#f3f4f6"
GREY_BD = "#7a828a"
WHITE = "#ffffff"
TEAL = "#179e6c"
TEAL_BG = "#e8f7f1"


def load_real_snippets():
    D = get_data("bciiv2a", 1)
    perturb.BAND = D["band"]
    X = D["XE"]
    chs = [7, 9, 11]
    x_clean = X[10, chs, :256]
    x_p1, _, _ = artgen.procedural(X[10:11], np.random.default_rng(11), D["band"], snr_lo=-3, snr_hi=0, p_gain=0.0)
    x_p2, _, _ = artgen.procedural(X[10:11], np.random.default_rng(29), D["band"], snr_lo=-6, snr_hi=-3, p_gain=0.0)
    X_emg = perturb.apply(X, "emg", 0, np.random.default_rng([0, 1, zlib.crc32("emg_0dB".encode())]), D["ctx"])
    x_test = X_emg[32, [16, 15, 7], :256]
    x_test_ref = X[32, [16, 15, 7], :256]
    return x_clean, x_p1[0, chs, :256], x_p2[0, chs, :256], x_test, x_test_ref


def draw_box(ax, x, y, w, h, title, sub="", fc=WHITE, ec=GREY_BD, lw=1.1,
             title_size=8.8, sub_size=8.3, sub_color=INK, r=0.10):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=10,
    )
    ax.add_patch(patch)
    cx = x + w / 2
    if sub:
        ax.text(cx, y + h * 0.68, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=INK, zorder=11)
        ax.text(cx, y + h * 0.27, sub, ha="center", va="center",
                fontsize=sub_size, color=sub_color, zorder=11)
    else:
        ax.text(cx, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=INK, zorder=11)
    return patch


def draw_diamond(ax, cx, cy, w, h, text, fc=WHITE, ec=BLUE, lw=1.15, fontsize=9.0):
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=10)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=INK, zorder=11)


def draw_arrow(ax, p0, p1, color=LINE, lw=1.05, ls="-", zorder=5):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>,head_length=4.0,head_width=2.3",
        color=color, linewidth=lw, linestyle=ls,
        shrinkA=0, shrinkB=0, zorder=zorder,
    )
    ax.add_patch(arr)


def draw_poly(ax, pts, color=LINE, lw=1.05, ls="-", zorder=5):
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=zorder)
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, zorder=zorder)


def draw_eeg_card(ax, x, y, w, h, sig, color=BLUE, ref=None, ref_color="#a3bdd9",
                  bg=WHITE, ec="#b8c0c8", title=None, sub=None, zbase=10):
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.08",
        facecolor=bg, edgecolor=ec, linewidth=0.9, zorder=zbase,
    )
    ax.add_patch(card)
    t = np.linspace(x + 0.08, x + w - 0.08, sig.shape[1])
    scale = np.percentile(np.abs(sig), 98) + 1e-6
    n_ch = sig.shape[0]
    pad_y = h * 0.18
    ys_c = np.linspace(y + h - pad_y, y + pad_y, n_ch)
    amp = (h - 2 * pad_y) / (2.4 * max(n_ch - 1, 1))
    for i in range(n_ch):
        if ref is not None:
            r_norm = np.clip(ref[i] / scale, -1.45, 1.45)
            ax.plot(t, ys_c[i] + r_norm * amp, color=ref_color, lw=0.55, alpha=0.85, zorder=zbase + 1)
        s_norm = np.clip(sig[i] / scale, -1.45, 1.45)
        ax.plot(t, ys_c[i] + s_norm * amp, color=color, lw=0.75, zorder=zbase + 2)
    if title:
        ax.text(x + w / 2, y + h + 0.09, title, ha="center", va="bottom",
                fontsize=8.3, fontweight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, y - 0.10, sub, ha="center", va="top",
                fontsize=8.3, color=INK)


def make_figure(out):
    x_cl, x_p1, x_p2, x_test, x_test_ref = load_real_snippets()

    fig, ax = plt.subplots(figsize=(7.16, 3.35))
    ax.set_xlim(0, 14.32)
    ax.set_ylim(0, 6.70)
    ax.axis("off")

    # =========================================================================
    # Panel a: Training (y: 3.35 .. 6.60)
    # =========================================================================
    ax.text(0.06, 6.38, "a", fontsize=10.5, fontweight="bold", color=INK, va="baseline", ha="left")
    ax.text(0.42, 6.38, "Training", fontsize=9.4, fontweight="bold", color=INK, va="baseline", ha="left")

    # Clean light PAE box around PAE-specific steps
    pae_box = FancyBboxPatch(
        (2.90, 3.32), 11.28, 1.82,
        boxstyle="round,pad=0.0,rounding_size=0.12",
        facecolor="#f3f8fd", edgecolor="#b5d0ee", linewidth=0.95, linestyle="--", zorder=1,
    )
    ax.add_patch(pae_box)
    ax.text(14.04, 5.02, "PAE", ha="right", va="top",
            fontsize=8.0, fontweight="bold", color=BLUE, zorder=2)

    # 1. Development EEG (D_dev) — strictly separated from held-out D_cal
    draw_eeg_card(
        ax, 0.14, 4.30, 1.66, 1.22, x_cl, color=BLUE,
        title="Dev. EEG", sub=r"$\mathcal{D}_{\mathrm{dev}}$ ($\approx 80\%$)", zbase=10,
    )

    # Split bus
    x_sp = 2.08
    ax.plot([1.80, x_sp], [4.91, 4.91], color=LINE, lw=1.05, zorder=5)

    # Upper lane: Decoder f_k
    y_dec, h_dec = 5.42, 0.78
    draw_poly(ax, [(x_sp, 4.91), (x_sp, y_dec + h_dec / 2), (3.15, y_dec + h_dec / 2)], color=LINE)
    ax.text(2.60, y_dec + h_dec / 2 + 0.10, r"folds $\neq k$", ha="center", va="bottom",
            fontsize=8.2, color=INK)
    draw_box(ax, 3.15, y_dec, 2.25, h_dec, r"Decoder $f_k$", "standard training",
             fc=GREY_BG, ec=GREY_BD, sub_size=7.8, sub_color=INK2)

    # Lower lane: Generator G
    y_gen, h_gen = 3.74, 0.88
    draw_poly(ax, [(x_sp, 4.91), (x_sp, y_gen + h_gen / 2), (3.15, y_gen + h_gen / 2)], color=LINE)
    ax.text(2.58, y_gen + h_gen / 2 + 0.10, r"fold $k$", ha="center", va="bottom",
            fontsize=8.2, color=INK)
    draw_box(ax, 3.15, y_gen, 2.25, h_gen, r"Generator $G$", "procedural",
             fc=ORANGE_BG, ec=ORANGE, sub_size=7.8, sub_color=INK2)

    # Corrupted copies stack
    draw_arrow(ax, (5.40, y_gen + h_gen / 2), (5.84, y_gen + h_gen / 2), color=LINE)
    draw_eeg_card(ax, 6.08, 3.94, 1.24, 0.78, x_p2, color=ORANGE, bg=WHITE, ec="#e2b48d", zbase=10)
    draw_eeg_card(ax, 5.96, 3.83, 1.24, 0.78, x_p1, color=ORANGE, bg=WHITE, ec="#e2b48d", zbase=14)
    draw_eeg_card(ax, 5.84, 3.72, 1.24, 0.78, x_cl, color=BLUE, bg=WHITE, ec="#a4c3e6", zbase=18)
    ax.text(6.58, 3.60, r"$x,\;\tilde{x}_1,\dots,\tilde{x}_R$", ha="center", va="top",
            fontsize=8.3, color=INK)

    # Out-of-fold scoring
    x_sc, w_sc = 7.78, 2.48
    draw_box(ax, x_sc, 3.74, w_sc, 0.88, r"Score ($f_k$)", r"$\phi_k(\tilde{x}),\;\mathrm{error}\;e$",
             fc=WHITE, ec=BLUE, lw=1.15, sub_size=8.5, sub_color=INK)
    draw_arrow(ax, (7.32, 4.18), (x_sc, 4.18), color=LINE)
    draw_poly(ax, [(5.40, y_dec + h_dec / 2), (x_sc + w_sc / 2, y_dec + h_dec / 2), (x_sc + w_sc / 2, 4.62)],
              color=LINE)
    ax.text(7.25, y_dec + h_dec / 2 + 0.09, r"unseen fold $k$", ha="center", va="bottom",
            fontsize=8.2, color=INK)

    # Monitor g
    x_mon, w_mon = 11.75, 2.25
    draw_arrow(ax, (x_sc + w_sc, 4.18), (x_mon, 4.18), color=BLUE, lw=1.15)
    ax.text((x_sc + w_sc + x_mon) / 2, 4.30, "LOSO\npool", ha="center", va="bottom",
            fontsize=7.8, color=INK, linespacing=1.08)
    draw_box(ax, x_mon, 3.74, w_mon, 0.88, r"Monitor $g$", "logistic reg.",
             fc=BLUE_BG, ec=BLUE, lw=1.25, sub_size=7.8, sub_color=INK2)

    # =========================================================================
    # Separator
    # =========================================================================
    ax.plot([0.06, 14.26], [3.04, 3.04], color="#d8d8d2", lw=0.85, zorder=1)

    # =========================================================================
    # Panel b: Deployment (y: 0.12 .. 2.94)
    # =========================================================================
    ax.text(0.06, 2.68, "b", fontsize=10.5, fontweight="bold", color=INK, va="baseline", ha="left")
    ax.text(0.42, 2.68, "Deployment", fontsize=9.4, fontweight="bold", color=INK, va="baseline", ha="left")

    y_dep, h_dep = 0.96, 0.88
    yc = y_dep + h_dep / 2  # 1.40

    # 1. Test trial
    draw_eeg_card(
        ax, 0.14, 0.84, 1.66, 1.12, x_test, color=ORANGE, ref=x_test_ref,
        title=r"Test trial $x$", zbase=10,
    )

    # 2. Ensemble
    x_ens, w_ens = 2.34, 2.42
    draw_arrow(ax, (1.80, yc), (x_ens, yc), color=LINE)
    draw_box(ax, x_ens, y_dep, w_ens, h_dep, r"Ensemble", r"$f_1\dots f_K \rightarrow \hat{y},\,\phi_k$",
             fc=GREY_BG, ec=GREY_BD, sub_size=8.4, sub_color=INK)

    # 3. Monitor score
    x_m2, w_m2 = 5.48, 2.58
    draw_arrow(ax, (x_ens + w_ens, yc), (x_m2, yc), color=LINE)
    ax.text((x_ens + w_ens + x_m2) / 2, yc + 0.11, r"$\phi_k$", ha="center", va="bottom",
            fontsize=8.5, color=INK)
    draw_box(ax, x_m2, y_dep, w_m2, h_dep, r"Monitor $g$", r"$s(x)=\mathrm{mean}_k\, g(\phi_k)$",
             fc=BLUE_BG, ec=BLUE, lw=1.2, sub_size=8.3, sub_color=INK)

    # Fixed weights transfer arrow from Panel a -> Panel b
    y_bus = 2.52
    draw_poly(
        ax,
        [(x_mon + w_mon / 2, 3.74), (x_mon + w_mon / 2, y_bus), (x_m2 + w_m2 / 2, y_bus), (x_m2 + w_m2 / 2, y_dep + h_dep)],
        color=BLUE, lw=1.05, ls="--",
    )
    ax.text((x_mon + w_mon / 2 + x_m2 + w_m2 / 2) / 2, y_bus + 0.08,
            "fixed weights (no extra calibration)", ha="center", va="bottom",
            fontsize=7.9, color=BLUE)

    # 4. Decision diamond
    cx_d = 9.68
    draw_arrow(ax, (x_m2 + w_m2, yc), (cx_d - 0.88, yc), color=LINE)
    draw_diamond(ax, cx_d, yc, 1.76, 0.98, r"$s(x) \leq \tau$", fc=WHITE, ec=BLUE, lw=1.15)

    # Fixed tau label cleanly underneath, fed exclusively by Held-out D_cal
    draw_box(ax, 5.20, 0.08, 2.75, 0.52, r"Held-out $\mathcal{D}_{\mathrm{cal}}$ ($\approx 20\%$)",
             fc=WHITE, ec=GREY_BD, lw=0.95, title_size=7.8, r=0.07)
    draw_arrow(ax, (7.95, 0.34), (8.45, 0.34), color=LINE)
    draw_box(ax, 8.45, 0.08, 2.46, 0.52, r"Fixed $\tau$ (90th pct.)",
             fc=GREY_BG, ec=GREY_BD, lw=0.95, title_size=7.8, r=0.07)
    draw_arrow(ax, (cx_d, 0.60), (cx_d, yc - 0.49), color=LINE, lw=0.95, ls="--")

    # 5. Outputs
    x_out, w_out = 11.78, 2.36
    y_yes, h_out = 1.62, 0.54
    draw_poly(ax, [(cx_d + 0.88, yc), (11.15, yc), (11.15, y_yes + h_out / 2), (x_out, y_yes + h_out / 2)],
              color=TEAL, lw=1.1)
    ax.text(11.45, y_yes + h_out / 2 + 0.08, "Yes", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color=TEAL)
    draw_box(ax, x_out, y_yes, w_out, h_out, r"Issue $\hat{y}$", fc=TEAL_BG, ec=TEAL, lw=1.05, title_size=8.6)

    y_no = 0.64
    draw_poly(ax, [(cx_d + 0.88, yc), (11.15, yc), (11.15, y_no + h_out / 2), (x_out, y_no + h_out / 2)],
              color=ORANGE, lw=1.1)
    ax.text(11.45, y_no + h_out / 2 + 0.08, "No", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color=ORANGE)
    draw_box(ax, x_out, y_no, w_out, h_out, "Abstain", fc=ORANGE_BG, ec=ORANGE, lw=1.05, title_size=8.6)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(out / "fig_overview.pdf", dpi=300)
    plt.close(fig)
    print("wrote", out / "fig_overview.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PAPER_RESULTS / "figs"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "pdf.fonttype": 42})
    make_figure(out)


if __name__ == "__main__":
    main()
