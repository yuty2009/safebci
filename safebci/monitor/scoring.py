"""Safety monitor and rejection scores: meta data, monitor fitting (logistic regression on clipped features), the
baseline scores, the unsupervised Gate, and per-condition / pooled evaluation at a CAL-calibrated threshold.
See experiments/analyze_safe.py for the definitions of all scores."""
import re

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from safebci import config
from safebci.storage import load_record, record_dir
from safebci.monitor.features import MODEL_NAMES, SQ_NAMES
from safebci.monitor.metrics import auroc, aurc, sorted_errors

FEAT_ALL = MODEL_NAMES + SQ_NAMES
CLIP = 20.0  # z-features of extreme artifacts are clipped before the monitor


def load(tag):
    out = {}
    for f in sorted(record_dir(tag).glob("s*_seed*.npz")):
        subj, seed = map(int, re.match(r"s(\d+)_seed(\d+)\.npz", f.name).groups())
        out[(subj, seed)] = load_record(f)
    return out


CONF_COLS = list(range(6))  # msp ent margin maxlogit energy mi: the decoder-output features that are not z-scored


def normalize_conf(rec, mode):
    """Make the decoder-output features comparable across paradigms. In place; returns rec.
    mode 'subject': z-score them against the subject's clean CAL trials (all K decoders pooled).
    mode 'classes': remove the dependence on the number of classes C, keeping their absolute meaning:
        1-MSP / (1-1/C), entropy / log C, energy + log C, mutual information / log C (margin, max logit unchanged)."""
    if mode == "subject":
        ref = rec["cal/f"][..., CONF_COLS].reshape(-1, len(CONF_COLS)).astype(np.float64)
        m, s = np.nanmean(ref, 0), np.nanstd(ref, 0) + 1e-6
    elif mode == "classes":
        C = rec["cal/probs"].shape[-1]
        m = np.array([0, 0, 0, 0, -np.log(C), 0])
        s = np.array([1 - 1 / C, np.log(C), 1, 1, 1, np.log(C)])
    else:
        raise ValueError(mode)
    for k in [k for k in rec if k.endswith("/f")]:
        f = rec[k].astype(np.float32, copy=True)
        f[..., CONF_COLS] = (f[..., CONF_COLS] - m) / s
        rec[k] = f
    return rec


def conds_of(rec):
    return [k.split("/")[0] for k in rec if k.endswith("/probs") and not k.startswith("cal")]


META_KINDS, META_REPS = None, None  # analysis-time ablations of the generator (set from the CLI)


def meta_xy(rec, clean_only=False):
    X = np.concatenate([rec["meta/f"], rec["meta/sq"]], 1)
    m = rec["meta/rep"] == 0 if clean_only else np.ones(len(X), bool)
    if not clean_only and META_KINDS is not None:
        m &= np.isin(rec["meta/kind"], ["clean", *META_KINDS])
    if not clean_only and META_REPS is not None:
        m &= rec["meta/rep"] <= META_REPS
    return np.nan_to_num(X[m], nan=0.0), rec["meta/wrong"][m]


def cond_x(rec, c):
    """(K, N, F) features for condition c (model features per decoder + shared SQ features)."""
    f, sq = rec[f"{c}/f"], rec[f"{c}/sq"]
    return np.nan_to_num(np.concatenate([f, np.broadcast_to(sq[None], (f.shape[0], *sq.shape))], 2), nan=0.0)


def make_learner(kind):
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                              l2_regularization=1.0)
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))


class _Const:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.tile([1 - self.p, self.p], (len(X), 1))


def fit_monitor(X, y, kind, cols):
    if y.min() == y.max():  # e.g. no out-of-fold error at all on clean data
        return _Const(float(y[0]))
    m = make_learner(kind)
    m.fit(np.clip(X[:, cols], -CLIP, CLIP), y)
    return m


def apply_monitor(m, Xk, cols):
    K, N, F = Xk.shape
    p = m.predict_proba(np.clip(Xk[:, :, cols].reshape(-1, len(cols)), -CLIP, CLIP))[:, 1]
    return p.reshape(K, N).mean(0)


def base_scores(rec, c):
    P = rec[f"{c}/probs"]                                   # (K, N, C)
    pm = P.mean(0)
    H = -(pm * np.log(pm + 1e-12)).sum(1)
    EH = -(P * np.log(P + 1e-12)).sum(2).mean(0)
    f = np.nan_to_num(rec[f"{c}/f"].mean(0), nan=0.0)
    sq = np.nan_to_num(rec[f"{c}/sq"], nan=0.0)
    ix = {n: i for i, n in enumerate(MODEL_NAMES)}
    jx = {n: i for i, n in enumerate(SQ_NAMES)}
    return {"ens_msp": 1 - pm.max(1), "ens_mi": H - EH, "mcd_mi": f[:, ix["mi"]], "maha": f[:, ix["maha"]],
            "energy": f[:, ix["energy"]], "sq_lv": np.maximum(sq[:, jx["lv_max"]], -sq[:, jx["lv_min"]]),
            "sq_riem": sq[:, jx["riem"]], "dsq": np.maximum(f[:, ix["dsq_max"]], -f[:, ix["dsq_min"]]),
            "tta": f[:, ix["tta_flip"]] + 1e-3 * f[:, ix["tta_kl"]]}


def all_scores(rec, monitors):
    conds = ["cal"] + conds_of(rec)
    S = {c: base_scores(rec, c) for c in conds}
    # unsupervised gate: max of CAL-standardised scores
    ref = S["cal"]
    st = {k: (np.median(ref[k]), np.subtract(*np.percentile(ref[k], [75, 25])) + 1e-9) for k in ("ens_msp", "sq_riem", "maha")}
    for c in conds:
        S[c]["gate"] = np.max([(S[c][k] - m) / s for k, (m, s) in st.items()], 0)
    for name, (m, cols) in monitors.items():
        for c in conds:
            S[c][name] = apply_monitor(m, cond_x(rec, c), cols)
    return S


GRID = np.round(np.arange(0.05, 1.0001, 0.05), 2)


def rc_curve(u, correct):
    """Selective risk (error rate among issued commands) when issuing the q fraction with the lowest score."""
    e, _ = sorted_errors(u, correct)
    err = np.cumsum(e) / np.arange(1, len(u) + 1)
    return err[np.maximum(1, np.round(GRID * len(u)).astype(int)) - 1]


def evaluate(rec, S, target_cov, curves=None):
    rows = []
    for c in conds_of(rec):
        y = rec[f"{c}/y"]
        correct = rec[f"{c}/probs"].mean(0).argmax(1) == y
        for meth, u in S[c].items():
            tau = np.quantile(S["cal"][meth], target_cov)
            keep = u <= tau
            rows.append(dict(cond=c, method=meth, acc=correct.mean(), cov=keep.mean(), wcr=(keep & ~correct).mean(),
                             ccr=(keep & correct).mean(), aurc=aurc(u, correct),
                             det=np.nan if c == "clean" else auroc(u, S["clean"][meth])))
        if c == "clean" and "art_clean" in rec:
            art = rec["art_clean"].astype(bool)
            if 0 < art.sum() < len(art):
                for meth, u in S[c].items():
                    rows.append(dict(cond="real_art_flagged", method=meth, det=auroc(u[art], u[~art]),
                                     acc=correct[art].mean()))
    # pooled over all test conditions: does the score rank wrong commands last *across* conditions?
    cs = conds_of(rec)
    correct = np.concatenate([rec[f"{c}/probs"].mean(0).argmax(1) == rec[f"{c}/y"] for c in cs])
    for meth in S["cal"]:
        u = np.concatenate([S[c][meth] for c in cs])
        keep = u <= np.quantile(S["cal"][meth], target_cov)
        rows.append(dict(cond="POOLED", method=meth, acc=correct.mean(), cov=keep.mean(), wcr=(keep & ~correct).mean(),
                         ccr=(keep & correct).mean(), aurc=aurc(u, correct)))
        if curves is not None:
            curves.append((meth, rc_curve(u, correct)))
    return rows


METHODS = ["ens_msp", "ens_mi", "mcd_mi", "energy", "maha", "dsq", "tta", "sq_lv", "sq_riem", "gate",
           "mon_clean", "mon_sq", "mon_noDT", "mon_dec", "mon_subj", "mon_loso"]
