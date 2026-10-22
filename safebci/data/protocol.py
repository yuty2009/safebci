"""Evaluation protocol per dataset: calibration/test data, natural and synthetic test conditions, trial-grouped
splits (all crops or replicas of one trial stay in the same split)."""
import numpy as np

from safebci.data import datasets, perturb


def get_data(name, subj, p300_group="trial", p300_blocks=20, p300_test="balanced", p300_gap=0):
    """Return calibration data (XT, yT, gT group ids), clean test data (XE, yE, artE flags), natural test sets,
    band, n_cls, ctx, and a synthetic-test flag.
    P300 only: p300_group 'block' groups the (chronologically ordered) calibration epochs into p300_blocks contiguous
    time blocks ('trial': each epoch and its replicas form one group). Neighbouring epochs across block boundaries
    can still overlap; p300_gap drops the first p300_gap epochs of every block after the first. A sufficient gap
    prevents calibration epochs in different blocks from sharing samples (Won2022: SOA 0.188 s, 0.8-s epochs -> 5);
    p300_test 'natural' keeps the natural target/non-target ratio of the test sets."""
    art = datasets.load_artifacts()
    if name in ("bciiv2a", "bciiv2b"):
        d = (datasets.load_bciiv2a(subj, tmin=0.5, tmax=4.0) if name == "bciiv2a"
             else datasets.load_bciiv2b(subj))
        XT, yT, XE, yE = d["X_T"], d["y_T"], d["X_E"], d["y_E"]
        ctx = {"eog_bank": art["EOG"], "emg_bank": art["EMG"], "B_eog": perturb.eog_propagation(XT, d["EOG_T"])}
        return dict(XT=XT, yT=yT, gT=np.arange(len(yT)), XE=XE, yE=yE, artE=d["art_E"], band=(4, 40),
                    n_cls=int(yT.max() + 1), ctx=ctx, synthetic=True, natural={})
    if name == "openbmi":
        d = datasets.load_openbmi(subj)
        XT, yT = d["X_T"], d["y_T"]
        # no EOG channels: frontal-to-parietal decaying propagation gain (FC 0.3, C 0.15, CP 0.08 per unit EOG)
        B = np.array([0.3] * 6 + [0.15] * 7 + [0.08] * 7, np.float32)[:, None]
        ctx = {"eog_bank": art["EOG"], "emg_bank": art["EMG"], "B_eog": B}
        return dict(XT=XT, yT=yT, gT=np.arange(len(yT)), XE=d["X_E"], yE=d["y_E"], artE=None, band=(4, 40),
                    n_cls=2, ctx=ctx, synthetic=True, natural={})
    if name == "mobile_ssvep":
        d = datasets.load_mobile_ssvep(subj)
        g = d["g_stand"]
        tr = g < 40  # first 40 standing trials (chronological) for calibration, last 20 as clean test
        nat = {s: (d[f"X_{s}"], d[f"y_{s}"]) for s in ("walk0.8", "walk1.6", "run2.0") if f"X_{s}" in d}
        return dict(XT=d["X_stand"][tr], yT=d["y_stand"][tr], gT=g[tr], XE=d["X_stand"][~tr], yE=d["y_stand"][~tr],
                    artE=None, band=(3, 40), n_cls=3, ctx=None, synthetic=False, natural=nat)
    if name == "benchmark":
        d = datasets.load_benchmark(subj)
        tr = d["block"] < 4  # blocks 1-4 for calibration, blocks 5-6 as test
        ctx = {"eog_bank": art["EOG"], "emg_bank": art["EMG"], "B_eog": datasets.eog_gain_from_names(d["ch_names"])}
        return dict(XT=d["X"][tr], yT=d["y"][tr], gT=d["g"][tr], XE=d["X"][~tr], yE=d["y"][~tr], artE=None,
                    band=(6, 40), n_cls=40, ctx=ctx, synthetic=True, natural={})
    if name in ("mamem_ssvep", "mamem1_ssvep"):
        d = datasets.load_mamem_ssvep(subj, subset=3 if name == "mamem_ssvep" else 1)
        # dataset 3: sessions a-c for calibration, d-e as test; dataset 1 (3-5 sessions): the last one (3-4
        # sessions) or two (5 sessions) as test
        n_ses = d["session"].max() + 1
        tr = d["session"] < (3 if n_ses == 5 else n_ses - 1)
        ctx = {"eog_bank": art["EOG"], "emg_bank": art["EMG"], "B_eog": datasets.eog_gain_from_names(d["ch_names"])}
        return dict(XT=d["X"][tr], yT=d["y"][tr], gT=d["g"][tr], XE=d["X"][~tr], yE=d["y"][~tr], artE=None,
                    band=(5, 40), n_cls=5, ctx=ctx, synthetic=True, natural={})
    if name in ("mobile_erp", "won2022"):
        # target/non-target: training set balanced by replicating targets (replicas share a group id, so they
        # always fall in the same fold); by default, test sets subsample non-targets -> accuracy = balanced acc.
        rng = np.random.default_rng([subj, 2022])
        if name == "mobile_erp":
            d = datasets.load_mobile_erp(subj)
            XT, yT, XE, yE = d["X_train"], d["y_train"], d["X_stand"], d["y_stand"]
            nat = {s: d[f"X_{s}"] for s in ("walk0.8", "walk1.6", "run2.0") if f"X_{s}" in d}
            nat = {s: (X, d[f"y_{s}"]) for s, X in nat.items()}
            ctx, synth = None, False
        else:
            d = datasets.load_won2022(subj)
            XT, yT, XE, yE = d["X_T"], d["y_T"], d["X_E"], d["y_E"]
            nat = {}
            ctx = {"eog_bank": art["EOG"], "emg_bank": art["EMG"], "B_eog": datasets.eog_gain_from_names(d["ch_names"])}
            synth = True
        rep = int(round((yT == 0).sum() / max(1, (yT == 1).sum())))
        g = np.arange(len(yT))
        if p300_group == "block":
            g = g * p300_blocks // len(yT)
            if p300_gap:
                first = np.r_[0, np.flatnonzero(np.diff(g)) + 1]           # first epoch of each block
                pos = np.arange(len(g)) - first[g]
                keep = (g == 0) | (pos >= p300_gap)
                XT, yT, g = XT[keep], yT[keep], g[keep]
        idx = np.concatenate([np.arange(len(yT))] + [np.where(yT == 1)[0]] * (rep - 1))
        XT, yT, gT = XT[idx], yT[idx], g[idx]

        def bal(X, y):
            if p300_test == "natural":
                return X, y
            i = datasets._balance(y, rng)
            return X[i], y[i]

        XE, yE = bal(XE, yE)
        nat = {s: bal(X, y) for s, (X, y) in nat.items()}
        return dict(XT=XT, yT=yT, gT=gT, XE=XE, yE=yE, artE=None, band=(1, 20), n_cls=2, ctx=ctx,
                    synthetic=synth, natural=nat)
    raise ValueError(name)


def group_split(groups, y, frac, rng):
    ug = np.unique(groups)
    lab = np.array([y[groups == u][0] for u in ug])
    pick = np.concatenate([rng.permutation(ug[lab == c])[: int(round(frac * (lab == c).sum()))] for c in np.unique(lab)])
    m = np.isin(groups, pick)
    return np.where(~m)[0], np.where(m)[0]


def group_kfold(groups, y, K, rng):
    ug = np.unique(groups)
    lab = np.array([y[groups == u][0] for u in ug])
    fold_of, i = {}, 0
    for c in np.unique(lab):  # round-robin continues across classes, so no fold is empty when classes are tiny
        for u in rng.permutation(ug[lab == c]):
            fold_of[u] = i % K
            i += 1
    f = np.array([fold_of[u] for u in groups])
    return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(K)]
