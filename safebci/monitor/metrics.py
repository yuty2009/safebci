"""Threshold-free metrics for rejection scores."""
import numpy as np
import pandas as pd


def sorted_errors(u, correct, w=None):
    """Errors (and weights) in increasing score order, with tied scores sharing their errors evenly, i.e. the
    expectation over random tie-breaking (saturated softmax outputs produce many exact ties)."""
    o = np.argsort(u, kind="stable")
    us, e = u[o], (~correct[o]).astype(float)
    ws = np.ones(len(u)) if w is None else w[o].astype(float)
    _, start, cnt = np.unique(us, return_index=True, return_counts=True)
    for s, n in zip(start[cnt > 1], cnt[cnt > 1]):
        e[s:s + n] = np.average(e[s:s + n], weights=ws[s:s + n])
    return e, ws


def aurc(u, correct):
    e, _ = sorted_errors(u, correct)
    return (np.cumsum(e) / np.arange(1, len(u) + 1)).mean()


def auroc(pos, neg):
    """P(score_pos > score_neg) with ties counted half."""
    s = np.concatenate([pos, neg])
    r = pd.Series(s).rank().to_numpy()
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
