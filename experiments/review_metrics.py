"""Error detection, selective prediction and calibration metrics from stored trial predictions.

Per subject/seed, condition (and pooled), method:
  aurc, err_auroc / err_auprc        error detection (wrong vs correct ensemble decision) within the condition
  risk@q                             selective risk when issuing the q fraction with the lowest score (equal coverage)
  wcr@ccr=t                          wrong-command rate when the rule issues just enough trials to reach a
                                     correct-command rate t (equal useful output); NaN if t is unreachable
  cov@risk<=r                        largest coverage whose selective risk is <= r (risk cap)
Pooled only:
  aurc_fam                           pooled AURC with every artifact family (and clean) given equal total weight
  aurc_clean{50,80}                  pooled AURC with clean trials re-weighted to 50 / 80 % of the total
  brier / ece / mean_s               calibration of the score against the ENSEMBLE error, plus the mean
  ens_err / mean_single_err          ensemble error rate and the mean error rate of the K single decoders
Methods: ens_msp, gate, mon_noDT (PAE), mon_clean (no exposure), mon_noMC (PAE without the MC-dropout feature),
mon_pert (same features and exposure data, but trained to detect *corruption* instead of decoder errors),
mon_2s (PAE trained on two features only: 1 - MSP and the Riemannian distance).

    python -m experiments.review_metrics --tags f_eegnet_2a f_eegnet_mssvep
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from safebci import config
from safebci.monitor.metrics import auroc, sorted_errors
from safebci.monitor.scoring import FEAT_ALL, all_scores, conds_of, fit_monitor, load, meta_xy

QS = [round(0.05 * i, 2) for i in range(1, 21)]
CCRS = [0.05, 0.1, 0.2, 0.3]
RISKS = [0.1, 0.2, 0.3]
METHODS = ["ens_msp", "gate", "mon_noDT", "mon_clean", "mon_noMC", "mon_pert", "mon_2s"]


def wrc(u, correct, w):
    """Weighted AURC: issue trials in increasing score order, risk = weighted error / weighted issued."""
    e, ws = sorted_errors(u, correct, w)
    cw, ce = np.cumsum(ws), np.cumsum(ws * e)
    return np.sum(ce / cw * ws) / cw[-1]


def rule_metrics(u, correct):
    n = len(u)
    e, _ = sorted_errors(u, correct)               # expected errors per sorted position (ties shared)
    k = np.arange(1, n + 1)
    risk = np.cumsum(e) / k
    ncor, nerr = np.cumsum(1 - e), np.cumsum(e)
    r = {"aurc": risk.mean()}
    if 0 < correct.sum() < n:
        r["err_auroc"] = auroc(u[~correct], u[correct])
        r["err_auprc"] = average_precision_score(~correct, u)
    for q in QS:
        r[f"risk@{q}"] = risk[max(1, int(round(q * n))) - 1]
    for t in CCRS:
        j = np.searchsorted(ncor, t * n - 1e-9)     # first prefix with >= t*n correct commands
        r[f"wcr@ccr={t}"] = nerr[j] / n if j < n else np.nan
    for rc in RISKS:
        ok = np.nonzero(risk <= rc)[0]
        r[f"cov@risk<={rc}"] = (ok.max() + 1) / n if len(ok) else 0.0
    return r


def frozen(u, correct, tau, y=None, yhat=None):
    """Deployable operating point: threshold frozen on the clean calibration trials (90 % coverage)."""
    keep = u <= tau
    r = {"f_cov": keep.mean(), "f_wcr": (keep & ~correct).mean(), "f_ccr": (keep & correct).mean()}
    if y is not None and yhat is not None:                   # P300: composition of the accepted epoch decisions
        t, nt = y == 1, y == 0
        r.update(f_hit=(keep & t & (yhat == 1)).sum() / max(1, t.sum()),          # targets accepted and detected
                 f_fa=(keep & nt & (yhat == 1)).sum() / max(1, nt.sum()),         # non-targets accepted as 'target'
                 f_acc_tfrac=(keep & t).sum() / keep.sum() if keep.any() else np.nan)  # share of targets among accepted
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    args = ap.parse_args()
    col = {n: i for i, n in enumerate(FEAT_ALL)}
    noDT = [col[n] for n in FEAT_ALL if not n.startswith(("dsq", "tta"))]
    noMC = [i for i in noDT if i != col["mi"]]
    two = [col["msp"], col["riem"]]
    for tag in args.tags:
        data = load(tag)
        rows = []
        for (subj, seed), rec in data.items():
            others = [v for (s, sd), v in data.items() if s != subj and sd == seed]
            Xo = np.concatenate([meta_xy(r)[0] for r in others])
            yo = np.concatenate([meta_xy(r)[1] for r in others])
            po = np.concatenate([r["meta/rep"] > 0 for r in others])          # corrupted copy vs clean trial
            Xc = np.concatenate([meta_xy(r, True)[0] for r in others])
            yc = np.concatenate([meta_xy(r, True)[1] for r in others])
            mons = {"mon_noDT": (fit_monitor(Xo, yo, "lr", noDT), noDT),
                    "mon_noMC": (fit_monitor(Xo, yo, "lr", noMC), noMC),
                    "mon_pert": (fit_monitor(Xo, po, "lr", noDT), noDT),
                    "mon_clean": (fit_monitor(Xc, yc, "lr", noDT), noDT),
                    "mon_2s": (fit_monitor(Xo, yo, "lr", two), two)}
            S = all_scores(rec, mons)
            cs = conds_of(rec)
            corr = {c: rec[f"{c}/probs"].mean(0).argmax(1) == rec[f"{c}/y"] for c in cs}
            tau = {m: np.quantile(S["cal"][m], 0.9) for m in METHODS}
            p300 = "won" in tag or "merp" in tag
            for c in cs:
                yhat = rec[f"{c}/probs"].mean(0).argmax(1)
                for m in METHODS:
                    rows.append(dict(subj=subj, seed=seed, cond=c, method=m, acc=corr[c].mean(),
                                     **rule_metrics(S[c][m], corr[c]),
                                     **frozen(S[c][m], corr[c], tau[m], *((rec[f"{c}/y"], yhat) if p300 else ()))))
            # pooled, with re-weighting of conditions
            cpool = np.concatenate([corr[c] for c in cs])
            fam = np.concatenate([[c.split("_")[0]] * len(corr[c]) for c in cs])
            isclean = fam == "clean"
            nf = {f: (fam == f).sum() for f in np.unique(fam)}
            w_fam = np.array([1.0 / nf[f] for f in fam])
            wrong_k = np.concatenate([rec[f"{c}/probs"].argmax(2) != rec[f"{c}/y"][None] for c in cs], 1)
            for m in METHODS:
                u = np.concatenate([S[c][m] for c in cs])
                r = dict(subj=subj, seed=seed, cond="POOLED", method=m, acc=cpool.mean(), **rule_metrics(u, cpool),
                         **frozen(u, cpool, tau[m]))
                r["aurc_fam"] = wrc(u, cpool, w_fam)
                for pc in (0.5, 0.8):
                    if isclean.any() and (~isclean).any():
                        w = np.where(isclean, pc / isclean.sum(), (1 - pc) / (~isclean).sum())
                        r[f"aurc_clean{int(pc * 100)}"] = wrc(u, cpool, w)
                if m.startswith("mon_") and m != "mon_pert":
                    e = (~cpool).astype(float)
                    r["brier"] = np.mean((u - e) ** 2)
                    bins = np.minimum((u * 10).astype(int), 9)
                    r["ece"] = sum(abs(u[bins == b].mean() - e[bins == b].mean()) * (bins == b).mean()
                                   for b in range(10) if (bins == b).any())
                    r["mean_s"] = u.mean()
                    r["brier_const"] = e.mean() * (1 - e.mean())    # best constant predictor (oracle base rate)
                    pm = np.concatenate([meta_xy(o)[1] for o in others]).mean()
                    r["brier_const_meta"] = np.mean((pm - e) ** 2)  # deployable constant: base rate of the meta data
                r["ens_err"] = 1 - cpool.mean()
                r["mean_single_err"] = wrong_k.mean()
                rows.append(r)
        out = config.RESULTS / tag / "review_metrics.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
