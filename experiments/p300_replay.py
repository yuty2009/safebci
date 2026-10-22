"""Character-level replay of the P300-Won2022 online runs (6 x 6 speller, 12 row/column codes, 15 repetitions).

Uses a natural-ratio run (run_safe --p300_test natural, tags *_won_blknat): every test epoch, in recording order, with
the ensemble probability of 'target' and the rejection scores. For each character and each rule:
  - an epoch is used as evidence only if the rule accepts it (score <= threshold frozen on the calibration epochs at
    90 % coverage; 'none' accepts every epoch);
  - evidence for a code = sum of the logit of p(target) over its accepted epochs in the first n repetitions;
  - the speller picks the row code (1-6) and the column code (7-12) with the largest evidence;
  - the character is withheld if fewer than --min_frac of its epochs were accepted or a row/column group has none.
Reported per subject, condition, rule and n: issued / withheld / correct / wrong characters (rates over all characters)
and the accuracy among issued characters. Test conditions are those of the run (clean + 17 controlled corruptions).

    python -m experiments.p300_replay --tags f_eegnet_won_blknat f_shallow_won_blknat f_deep_won_blknat
"""
import argparse

import numpy as np
import pandas as pd

from safebci import config
from safebci.data.datasets import load_won2022_codes
from safebci.monitor.scoring import FEAT_ALL, all_scores, conds_of, fit_monitor, load, meta_xy

RULES = ["none", "ens_msp", "gate", "mon_noDT"]
NREP = [3, 5, 10, 15]


def replay(pt, accepted, codes, run, char, n_rep, min_frac):
    """Per-character outcome: 1 correct, 0 wrong, -1 withheld."""
    ev = np.log(np.clip(pt, 1e-6, 1 - 1e-6) / np.clip(1 - pt, 1e-6, 1))
    out = []
    for r, c in np.unique(np.stack([run, char], 1), axis=0):
        m = np.where((run == r) & (char == c))[0]
        m = m[: 12 * n_rep]                                        # first n repetitions (12 flashes each)
        acc = accepted[m]
        tgt = codes["code"][m][codes["target"][m] == 1]
        if acc.mean() < min_frac:
            out.append(-1)
            continue
        score = np.full(13, -np.inf)
        for k in range(1, 13):
            sel = acc & (codes["code"][m] == k)
            if sel.any():
                score[k] = ev[m][sel].sum()
        if not (np.isfinite(score[1:7]).any() and np.isfinite(score[7:13]).any()):
            out.append(-1)
            continue
        row, col = 1 + np.argmax(score[1:7]), 7 + np.argmax(score[7:13])
        out.append(int(set(np.unique(tgt)) == {row, col}))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--min_frac", type=float, default=0.5)
    args = ap.parse_args()
    col = {n: i for i, n in enumerate(FEAT_ALL)}
    noDT = [col[n] for n in FEAT_ALL if not n.startswith(("dsq", "tta"))]
    for tag in args.tags:
        data = load(tag)
        rows = []
        for (subj, seed), rec in data.items():
            others = [v for (s, sd), v in data.items() if s != subj and sd == seed]
            Xo = np.concatenate([meta_xy(r)[0] for r in others])
            yo = np.concatenate([meta_xy(r)[1] for r in others])
            S = all_scores(rec, {"mon_noDT": (fit_monitor(Xo, yo, "lr", noDT), noDT)})
            codes = load_won2022_codes(subj)
            assert len(codes["target"]) == len(rec["clean/y"]) and (codes["target"] == rec["clean/y"]).all()
            for c in conds_of(rec):
                pt = rec[f"{c}/probs"].mean(0)[:, 1]
                for rule in RULES:
                    if rule == "none":
                        accepted = np.ones(len(pt), bool)
                    else:
                        accepted = S[c][rule] <= np.quantile(S["cal"][rule], 0.9)
                    for n in NREP:
                        o = replay(pt, accepted, codes, codes["run"], codes["char"], n, args.min_frac)
                        issued = o >= 0
                        rows.append(dict(subj=subj, seed=seed, cond=c, rule=rule, n_rep=n, epoch_cov=accepted.mean(),
                                         issued=issued.mean(), correct=(o == 1).mean(), wrong=(o == 0).mean(),
                                         acc_issued=(o[issued] == 1).mean() if issued.any() else np.nan))
            print(tag, subj, seed, flush=True)
        out = config.RESULTS / tag / "p300_replay.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
