"""Per-trial features for the safety monitor.

Input-space (model-free) signal-quality features, z-scored against the subject's own training trials:
  lv_max / lv_min / lv_mean : per-channel log-variance z (max, min, mean over channels)
  ptp      : log maximum absolute amplitude z      kurt : max channel excess kurtosis z
  ll       : log line-length z                      lowr / highr : log power ratio <8 Hz, >25 Hz (z)
  riem     : Riemannian (AIRM) distance of the trial covariance to the training mean covariance (z of log)
Model-space features of one decoder:
  msp, ent, margin, maxlogit, energy, mi (MC-dropout mutual information), maha (log min class Mahalanobis
  distance in the penultimate layer, z w.r.t. the training features), fnorm (log feature norm, z)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import eigh
from scipy.stats import kurtosis

from safebci import config

SQ_NAMES = ["lv_max", "lv_min", "lv_mean", "ptp", "kurt", "ll", "lowr", "highr", "riem"]
MODEL_NAMES = ["msp", "ent", "margin", "maxlogit", "energy", "mi", "maha", "fnorm",
               "dsq_max", "dsq_min", "dsq_mean", "tta_flip", "tta_kl"]
# dsq_* : decoder-space signal quality = log-variance z of the decoder's own first spatio-spectral components
# tta_* : prediction instability under mild input jitter (fraction of flipped decisions, mean KL)


# ----------------------------------------------------------------------------- input space
def _covs(X, shrink=0.05):
    X = X - X.mean(2, keepdims=True)
    S = np.einsum("nct,ndt->ncd", X, X) / X.shape[2]
    tr = np.trace(S, axis1=1, axis2=2) / S.shape[1]
    return (1 - shrink) * S + shrink * tr[:, None, None] * np.eye(S.shape[1])[None]


def _powm(M, p):
    w, V = eigh(M)
    return (V * np.maximum(w, 1e-12) ** p) @ V.T


def _logm_sym(M):
    w, V = np.linalg.eigh(M)
    return np.einsum("...ij,...j,...kj->...ik", V, np.log(np.maximum(w, 1e-12)), V)


def _expm_sym(M):
    w, V = np.linalg.eigh(M)
    return (V * np.exp(w)) @ V.T


def _raw_sq(X, fs=config.SFREQ):
    X = X.astype(np.float64)
    lv = np.log(X.var(2) + 1e-6)                                   # (N, C)
    ptp = np.log(np.abs(X).max((1, 2)) + 1e-6)
    ku = np.nan_to_num(kurtosis(X, axis=2), nan=0.0).max(1)  # flat channels -> 0
    ll = np.log(np.abs(np.diff(X, axis=2)).mean((1, 2)) + 1e-6)
    P = np.abs(np.fft.rfft(X, axis=2)) ** 2
    f = np.fft.rfftfreq(X.shape[2], 1 / fs)
    tot = P.sum((1, 2)) + 1e-12
    lowr = np.log(P[:, :, f < 8].sum((1, 2)) / tot + 1e-6)
    highr = np.log(P[:, :, f > 25].sum((1, 2)) / tot + 1e-6)
    return lv, ptp, ku, ll, lowr, highr


class SQRef:
    """Reference statistics of the clean training trials."""

    def __init__(self, Xref):
        lv, ptp, ku, ll, lowr, highr = _raw_sq(Xref)
        self.lv_m, self.lv_s = lv.mean(0), lv.std(0) + 1e-6
        self.sc = {}
        for k, v in (("ptp", ptp), ("kurt", ku), ("ll", ll), ("lowr", lowr), ("highr", highr)):
            self.sc[k] = (v.mean(), v.std() + 1e-6)
        S = _covs(Xref)
        self.M = _expm_sym(_logm_sym(S).mean(0))                     # log-Euclidean mean
        self.Mi = _powm(self.M, -0.5)
        d = self._riem(S)
        self.sc["riem"] = (np.log(d).mean(), np.log(d).std() + 1e-6)

    def _riem(self, S):
        A = self.Mi[None] @ S @ self.Mi[None]
        w = np.linalg.eigvalsh(A)
        return np.sqrt((np.log(np.maximum(w, 1e-12)) ** 2).sum(1)) + 1e-9

    def __call__(self, X):
        lv, ptp, ku, ll, lowr, highr = _raw_sq(X)
        z = (lv - self.lv_m) / self.lv_s
        out = {"lv_max": z.max(1), "lv_min": z.min(1), "lv_mean": z.mean(1)}
        raw = {"ptp": ptp, "kurt": ku, "ll": ll, "lowr": lowr, "highr": highr,
               "riem": np.log(self._riem(_covs(X)))}
        for k, v in raw.items():
            m, s = self.sc[k]
            out[k] = (v - m) / s
        return np.stack([out[k] for k in SQ_NAMES], 1).astype(np.float32)


# ----------------------------------------------------------------------------- model space
def _split(net):
    """net = Sequential(Normalizer, backbone) -> (feature_fn, classifier)."""
    norm, bb = net[0], net[1]
    return (lambda x: bb.features(norm(x))), bb.classifier


_EARLY = {"EEGNet": 4, "ShallowConvNet": 3, "DeepConvNet": 4}  # modules of .features up to the first nonlinearity


@torch.no_grad()
def early_logvar(net, X, dev, bs=512):
    norm, bb = net[0], net[1]
    head = bb.features[: _EARLY[type(bb).__name__]]
    out = []
    for i in range(0, len(X), bs):
        a = head(norm(torch.as_tensor(X[i:i + bs], device=dev)))       # (B, F, 1, T')
        out.append(torch.log(a.flatten(2).var(2) + 1e-6))
    return torch.cat(out)                                               # (N, F)


@torch.no_grad()
def embed(net, X, dev, bs=512):
    net.eval()
    fe, clf = _split(net)
    H, L = [], []
    for i in range(0, len(X), bs):
        h = fe(torch.as_tensor(X[i:i + bs], device=dev))
        H.append(h)
        L.append(clf(h))
    return torch.cat(H), torch.cat(L)


class FeatRef:
    """Class-conditional Gaussian (tied covariance, shrinkage) on penultimate features of the training data."""

    def __init__(self, net, Xtr, ytr, dev, n_cls):
        H, _ = embed(net, Xtr, dev)
        H = H.double()
        y = torch.as_tensor(ytr, device=dev)
        self.mu = torch.stack([H[y == c].mean(0) if (y == c).any() else H.mean(0) for c in range(n_cls)])
        R = H - self.mu[y]
        S = R.T @ R / len(H)
        S = 0.9 * S + 0.1 * torch.trace(S) / S.shape[0] * torch.eye(S.shape[0], device=dev, dtype=S.dtype)
        self.P = torch.linalg.inv(S)
        d, n = self._raw(H)
        self.sc = {"maha": (d.mean().item(), d.std().item() + 1e-6), "fnorm": (n.mean().item(), n.std().item() + 1e-6)}
        lv = early_logvar(net, Xtr, dev)
        self.lv_m, self.lv_s = lv.mean(0), lv.std(0) + 1e-6
        self.x_rms = float(np.sqrt((Xtr ** 2).mean()))

    def _raw(self, H):
        H = H.double()
        D = H[:, None, :] - self.mu[None]                            # (N, K, F)
        m = torch.einsum("nkf,fg,nkg->nk", D, self.P, D).min(1).values
        return torch.log(m + 1e-6), torch.log(H.norm(dim=1) + 1e-6)

    def __call__(self, H):
        d, n = self._raw(H)
        return ((d - self.sc["maha"][0]) / self.sc["maha"][1], (n - self.sc["fnorm"][0]) / self.sc["fnorm"][1])


@torch.no_grad()
def model_feats(net, fref: FeatRef, X, dev, S_mc=10, bs=512):
    """Returns (probs (N, K), feats (N, len(MODEL_NAMES)))."""
    H, L = embed(net, X, dev, bs)
    p = F.softmax(L, -1)
    top2 = p.topk(2, dim=1).values
    ent = -(p * torch.log(p + 1e-12)).sum(1)
    # MC-dropout mutual information
    for m in net.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    ps = []
    for _ in range(S_mc):
        ps.append(torch.cat([F.softmax(net(torch.as_tensor(X[i:i + bs], device=dev)), -1)
                             for i in range(0, len(X), bs)]))
    net.eval()
    ps = torch.stack(ps)
    pm = ps.mean(0)
    mi = (-(pm * torch.log(pm + 1e-12)).sum(1) + (ps * torch.log(ps + 1e-12)).sum(2).mean(0)).clamp_min(0)
    maha, fn = fref(H)
    z = (early_logvar(net, X, dev, bs) - fref.lv_m) / fref.lv_s
    # test-time jitter: white noise at 20 % of the training RMS + per-channel gain N(1, 0.1)
    g = torch.Generator(device=dev).manual_seed(0)
    yhat, flips, kls = p.argmax(1), [], []
    for _ in range(S_mc):
        q = []
        for i in range(0, len(X), bs):
            x = torch.as_tensor(X[i:i + bs], device=dev)
            x = x * (1 + 0.1 * torch.randn(x.shape[0], x.shape[1], 1, device=dev, generator=g))                 + 0.2 * fref.x_rms * torch.randn(x.shape, device=dev, generator=g)
            q.append(F.softmax(net(x), -1))
        q = torch.cat(q)
        flips.append((q.argmax(1) != yhat).float())
        kls.append((p * (torch.log(p + 1e-12) - torch.log(q + 1e-12))).sum(1))
    f = torch.stack([1 - top2[:, 0], ent, -(top2[:, 0] - top2[:, 1]), -L.max(1).values,
                     -torch.logsumexp(L, 1), mi, maha.float(), fn.float(),
                     z.max(1).values, z.min(1).values, z.mean(1),
                     torch.stack(flips).mean(0), torch.log(torch.stack(kls).mean(0) + 1e-6)], 1)
    return p.cpu().numpy(), f.cpu().numpy().astype(np.float32)
