"""Decoder training: fit_decoder (cross-fitted decoders of PAE, optional artifact-exposure training) and the
det / mcd / ens / bnn predictors of the motivation study (train_predictor). Models take raw band-passed EEG in microvolts (B, C, T)."""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from safebci.data import artgen
from safebci.models.nets import Predictor, build_net, kl_of, set_use_mean

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Normalizer(nn.Module):
    """Fixed per-channel standardisation from training data, so perturbations stay in microvolts."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("m", torch.as_tensor(mean, dtype=torch.float32)[:, None])
        self.register_buffer("s", torch.as_tensor(std, dtype=torch.float32)[:, None])

    def forward(self, x):
        return ((x - self.m) / self.s).unsqueeze(1)


def _set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def _fit(net, bayes, Xtr, ytr, Xva, yva, epochs, lr, bs, kl_beta, seed):
    _set_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=0 if bayes else 5e-4)
    Xtr, ytr = torch.as_tensor(Xtr, device=DEV), torch.as_tensor(ytr, device=DEV)
    Xva, yva = torch.as_tensor(Xva, device=DEV), torch.as_tensor(yva, device=DEV)
    N = len(Xtr)
    best, best_loss = None, float("inf")
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(N, device=DEV)
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(net(Xtr[idx]), ytr[idx])
            if bayes:
                loss = loss + kl_beta * kl_of(net) / N
            opt.zero_grad()
            loss.backward()
            opt.step()
        # model selection on validation NLL of the predictive distribution
        if ep >= epochs // 3 and (ep % 5 == 4 or ep == epochs - 1):
            net.eval()
            with torch.no_grad():
                S = 10 if bayes else 1
                p = torch.stack([F.softmax(net(Xva), -1) for _ in range(S)]).mean(0)
                vloss = F.nll_loss(torch.log(p + 1e-12), yva).item()
            if vloss < best_loss:
                best_loss, best = vloss, copy.deepcopy(net.state_dict())
    net.load_state_dict(best)
    net.eval()
    return net


def train_predictor(family, arch, Xtr, ytr, Xva, yva, n_cls, seed, epochs=150, lr=1e-3, bs=64,
                    n_ens=5, kl_beta=1.0, sigma0=0.1, n_samples=30):
    mean, std = Xtr.mean((0, 2)), Xtr.std((0, 2)) + 1e-6
    C, T = Xtr.shape[1:]
    bayes = family == "bnn"
    n_models = n_ens if family == "ens" else 1
    nets = []
    for k in range(n_models):
        _set_seed(seed * 100 + k)
        net = nn.Sequential(Normalizer(mean, std), build_net(arch, C, T, n_cls, bayes=bayes, sigma0=sigma0)).to(DEV)
        nets.append(_fit(net, bayes, Xtr, ytr, Xva, yva, epochs, lr, bs, kl_beta, seed * 100 + k))
    return Predictor(family, nets, n_samples=n_samples).to(DEV)


@torch.no_grad()
def predict(pred: Predictor, X, S=None, bs=256):
    """Returns predictive probs (N, K) and mutual information (N,) (0 for deterministic)."""
    P, MI = [], []
    for i in range(0, len(X), bs):
        x = torch.as_tensor(X[i:i + bs], device=DEV)
        ps = pred.sample_probs(x, S)
        p = ps.mean(0)
        H = -(p * torch.log(p + 1e-12)).sum(1)
        EH = -(ps * torch.log(ps + 1e-12)).sum(2).mean(0)
        P.append(p.cpu())
        MI.append((H - EH).clamp_min(0).cpu())
    return torch.cat(P).numpy(), torch.cat(MI).numpy()


def bnn_mean_predictor(pred: Predictor):
    """Deterministic BNN copy using posterior means to isolate posterior sampling from Bayesian training."""
    net = copy.deepcopy(pred.nets[0])
    set_use_mean(net, True)
    return Predictor("det", [net]).to(DEV)


def fit_decoder(arch, X, y, n_cls, seed, epochs, lr=1e-3, bs=64, aug=0.0, band=(4, 40), n_pool=8, aug_snr_lo=-6.0, aug_pgain=0.2, soft_k=0.0):
    """aug > 0: artifact-exposure training. Each epoch, a fraction `aug` of the training trials is replaced by a
    procedurally perturbed copy (drawn from a pre-generated pool of n_pool copies, generic generator only)."""
    _set_seed(seed)
    C, T = X.shape[1:]
    net = nn.Sequential(Normalizer(X.mean((0, 2)), X.std((0, 2)) + 1e-6), build_net(arch, C, T, n_cls)).to(DEV)
    pool = None
    if aug > 0:
        r = np.random.default_rng([seed, 991])
        gen = [artgen.procedural(X, r, band, snr_lo=aug_snr_lo, p_gain=aug_pgain) for _ in range(n_pool)]
        pool = torch.as_tensor(np.stack([g[0] for g in gen]), device=DEV)
        # severity-calibrated targets: w = sigmoid(SNR / soft_k) of one-hot, rest uniform (soft_k=0: hard labels)
        snr = np.nan_to_num(np.stack([g[2] for g in gen]).astype(float), nan=np.inf)
        w = 1 / (1 + np.exp(-snr / soft_k)) if soft_k > 0 else np.ones_like(snr)
        pool_w = torch.as_tensor(w, dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, yt = torch.as_tensor(X, device=DEV), torch.as_tensor(y, device=DEV)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), device=DEV)
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            xb = Xt[idx]
            tgt = F.one_hot(yt[idx], n_cls).float()
            if pool is not None:
                m = torch.rand(len(idx), device=DEV) < aug
                k = torch.randint(0, pool.shape[0], (len(idx),), device=DEV)
                xb = torch.where(m[:, None, None], pool[k, idx], xb)
                w = torch.where(m, pool_w[k, idx], torch.ones_like(m, dtype=torch.float32))[:, None]
                tgt = w * tgt + (1 - w) / n_cls
            loss = -(tgt * F.log_softmax(net(xb), -1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    return net
