"""Fit the safety monitor and compare rejection rules.

Rejection scores (higher = abstain); thresholds are set on CAL (clean calibration trials of the training session)
to the target coverage, then frozen.
  ens_msp, ens_mi        : ensemble confidence / mutual information (standard Bayesian-style baselines)
  mcd_mi, maha, energy   : averaged over the K decoders
  sq_lv, sq_riem         : signal-quality detectors (max |channel log-var z|, Riemannian distance z)
  gate                   : unsupervised combination max(z(ens_msp), z(sq_riem), z(maha)) (z w.r.t. CAL)
  mon_*                  : learned safety monitor P(wrong | features), averaged over the K decoders
      mon_subj   fitted on this subject's out-of-fold meta data (clean + procedural artifacts)
      mon_loso   fitted on the meta data of all OTHER subjects (subject-independent, zero extra calibration)
      mon_clean  as mon_loso but trained on clean OOF data only (ablation: no artifact exposure)
      mon_model / mon_sq : as mon_loso with model-only / signal-quality-only features (ablation)
Metrics per condition: acc (no rejection), cov, wcr (= issued & wrong / all), ccr (= issued & correct / all), aurc.

    python -m experiments.analyze_safe --tag safe_2a [--target_cov 0.9] [--learner lr|hgb]
"""
import argparse

import numpy as np
import pandas as pd

from safebci import config
from safebci.monitor import scoring
from safebci.monitor.features import SQ_NAMES
from safebci.monitor.scoring import FEAT_ALL, GRID, METHODS, all_scores, evaluate, fit_monitor, load, meta_xy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--target_cov", type=float, default=0.9)
    ap.add_argument("--learner", default="lr", choices=["lr", "hgb"])
    ap.add_argument("--train_tags", nargs="*", default=None,
                    help="extra tags whose meta data are pooled into the LOSO monitor (cross-dataset)")
    ap.add_argument("--xdata_only", action="store_true",
                    help="monitor trained ONLY on --train_tags data (pure cross-dataset transfer)")
    ap.add_argument("--kinds", nargs="*", default=None, help="procedural kinds kept in the meta data (ablation)")
    ap.add_argument("--reps", type=int, default=None, help="max procedural replicates kept (ablation)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--monitors", nargs="*", default=None,
                    help="fit only these monitors (default: all); baselines that need no fitting are always scored")
    ap.add_argument("--norm_conf", choices=["subject", "classes"], default=None,
                    help="normalise the confidence / MC-dropout features (see scoring.normalize_conf)")
    args = ap.parse_args()
    scoring.META_KINDS, scoring.META_REPS = args.kinds, args.reps

    data = load(args.tag)
    extra = {}
    for t in args.train_tags or []:
        extra.update({(t, *k): v for k, v in load(t).items()})
    if args.norm_conf:
        for rec in [*data.values(), *extra.values()]:
            scoring.normalize_conf(rec, args.norm_conf)
    col = {n: i for i, n in enumerate(FEAT_ALL)}
    conf = ["msp", "ent", "margin", "maxlogit", "energy", "mi"]
    dec = conf + ["maha", "fnorm", "dsq_max", "dsq_min", "dsq_mean", "tta_flip", "tta_kl"]
    groups = {"all": FEAT_ALL, "dec": dec, "sq": SQ_NAMES,
              "noDT": [n for n in FEAT_ALL if not n.startswith(("dsq", "tta"))]}
    groups = {k: [col[n] for n in v] for k, v in groups.items()}

    rows, curve_rows = [], []
    for (subj, seed), rec in data.items():
        others = [] if args.xdata_only else [v for (s, sd), v in data.items() if s != subj and sd == seed]
        others += [v for k, v in extra.items() if k[2] == seed]
        Xo = np.concatenate([meta_xy(r)[0] for r in others])
        yo = np.concatenate([meta_xy(r)[1] for r in others])
        Xc = np.concatenate([meta_xy(r, True)[0] for r in others])
        yc = np.concatenate([meta_xy(r, True)[1] for r in others])
        Xs, ys = meta_xy(rec)
        g = groups
        spec = {"mon_subj": (Xs, ys, g["all"]), "mon_loso": (Xo, yo, g["all"]), "mon_clean": (Xc, yc, g["all"]),
                "mon_dec": (Xo, yo, g["dec"]), "mon_noDT": (Xo, yo, g["noDT"]), "mon_sq": (Xo, yo, g["sq"])}
        mons = {name: (fit_monitor(X, y, args.learner, cols), cols) for name, (X, y, cols) in spec.items()
                if args.monitors is None or name in args.monitors}
        S = all_scores(rec, mons)
        cur = []
        for r in evaluate(rec, S, args.target_cov, cur):
            rows.append(dict(subj=subj, seed=seed, **r))
        for meth, risk in cur:
            curve_rows += [dict(subj=subj, seed=seed, method=meth, cov=c, risk=r) for c, r in zip(GRID, risk)]

    df = pd.DataFrame(rows)
    sfx = ("_x" + "+".join(args.train_tags) + ("only" if args.xdata_only else "")) if args.train_tags else ""
    out = config.RESULTS / args.tag / f"safe_{args.learner}_cov{args.target_cov}{sfx}{args.suffix}.csv"
    df.to_csv(out, index=False)
    pd.DataFrame(curve_rows).to_csv(str(out).replace(".csv", "_rc.csv"), index=False)
    report(df, args)





def report(df, args):
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 30)
    meths = [m for m in METHODS if m in df.method.unique()]
    d = df[df.cond != "real_art_flagged"]
    conds = list(dict.fromkeys(d.cond))
    print(f"### {args.tag}  learner={args.learner}  target cov={args.target_cov}  "
          f"({df.subj.nunique()} subjects x {df.seed.nunique()} seeds)")
    acc = d[d.method == meths[0]].groupby("cond").acc.mean().reindex(conds)
    print("\nensemble accuracy without rejection:\n" + (acc * 100).round(1).to_string())
    for metric in ("wcr", "ccr", "cov"):
        t = d.groupby(["cond", "method"])[metric].mean().unstack()[meths].reindex(conds) * 100
        pert = [c for c in conds if c not in ("clean", "POOLED")]
        t.loc["MEAN(perturbed)"] = t.loc[pert].mean()
        print(f"\n=== {metric} (%)\n" + t.round(1).to_string())
    t = d.groupby(["cond", "method"]).aurc.mean().unstack()[meths].reindex(conds) * 100
    t.loc["MEAN"] = t.drop(index="POOLED").mean()
    print("\n=== AURC (%) (lower better)\n" + t.round(1).to_string())
    a = df[df.cond == "real_art_flagged"]
    if len(a):
        print("\n=== AUROC: score separates expert-flagged artifact trials (clean session E)\n"
              + (a.groupby("method").det.mean()[meths] * 100).round(1).to_string())


if __name__ == "__main__":
    main()
