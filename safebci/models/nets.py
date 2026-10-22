"""EEG backbones (EEGNet / ShallowConvNet / DeepConvNet) with swappable deterministic or Bayesian layers,
plus a unified stochastic-predictor interface used by uncertainty estimation and attacks.

Model families
  det : deterministic network (dropout off at test)
  mcd : same network, dropout kept on at test (MC dropout)
  ens : K independently trained deterministic networks (deep ensemble)
  bnn : mean-field Gaussian weights trained with Bayes by Backprop (no dropout)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- Bayesian layers
class _BayesMixin:
    """Mean-field Gaussian weights w = mu + softplus(rho) * eps, prior N(0, sigma0^2)."""

    use_mean = False  # if True, use posterior means (deterministic forward)

    def _init_bayes(self, shape_w, shape_b, sigma0, rho_init):
        self.sigma0 = sigma0
        self.w_mu = nn.Parameter(torch.empty(shape_w))
        self.w_rho = nn.Parameter(torch.full(shape_w, rho_init))
        if shape_b is not None:
            self.b_mu = nn.Parameter(torch.zeros(shape_b))
            self.b_rho = nn.Parameter(torch.full(shape_b, rho_init))
        else:
            self.b_mu = self.b_rho = None
        nn.init.kaiming_uniform_(self.w_mu, a=math.sqrt(5))

    def _sample(self, mu, rho):
        if self.use_mean:
            return mu
        return mu + F.softplus(rho) * torch.randn_like(mu)

    def weights(self):
        w = self._sample(self.w_mu, self.w_rho)
        b = None if self.b_mu is None else self._sample(self.b_mu, self.b_rho)
        return w, b

    def kl(self):
        """Closed-form KL(q || N(0, sigma0^2)) summed over parameters."""
        total = 0.0
        for mu, rho in ((self.w_mu, self.w_rho), (self.b_mu, self.b_rho)):
            if mu is None:
                continue
            sig = F.softplus(rho)
            total = total + (torch.log(self.sigma0 / sig) + (sig ** 2 + mu ** 2) / (2 * self.sigma0 ** 2) - 0.5).sum()
        return total

    def snr(self):
        return (self.w_mu.abs() / F.softplus(self.w_rho)).detach()


class BayesConv2d(_BayesMixin, nn.Module):
    def __init__(self, cin, cout, kernel_size, stride=1, padding=0, groups=1, bias=True,
                 sigma0=0.1, rho_init=-5.0):
        super().__init__()
        ks = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride, self.padding, self.groups = stride, padding, groups
        self._init_bayes((cout, cin // groups, *ks), (cout,) if bias else None, sigma0, rho_init)

    def forward(self, x):
        w, b = self.weights()
        return F.conv2d(x, w, b, self.stride, self.padding, 1, self.groups)


class BayesLinear(_BayesMixin, nn.Module):
    def __init__(self, cin, cout, bias=True, sigma0=0.1, rho_init=-5.0):
        super().__init__()
        self._init_bayes((cout, cin), (cout,) if bias else None, sigma0, rho_init)

    def forward(self, x):
        w, b = self.weights()
        return F.linear(x, w, b)


class LayerFactory:
    def __init__(self, bayes=False, sigma0=0.1):
        self.bayes, self.sigma0 = bayes, sigma0

    def conv(self, *a, **k):
        return BayesConv2d(*a, sigma0=self.sigma0, **k) if self.bayes else nn.Conv2d(*a, **k)

    def linear(self, *a, **k):
        return BayesLinear(*a, sigma0=self.sigma0, **k) if self.bayes else nn.Linear(*a, **k)


# ----------------------------------------------------------------------------- backbones
class Square(nn.Module):
    def forward(self, x):
        return x * x


class SafeLog(nn.Module):
    def forward(self, x):
        return torch.log(torch.clamp(x, min=1e-6))


class EEGNet(nn.Module):
    """EEGNet-8,2 (Lawhern et al. 2018). Input: (B, 1, C, T)."""

    def __init__(self, n_ch, n_t, n_cls, lf: LayerFactory, F1=8, D=2, F2=16, k1=64, drop=0.25):
        super().__init__()
        p = 0.0 if lf.bayes else drop
        self.features = nn.Sequential(
            lf.conv(1, F1, (1, k1), padding=(0, k1 // 2), bias=False),
            nn.BatchNorm2d(F1),
            lf.conv(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(p),
            lf.conv(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            lf.conv(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(p),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_feat = self.features(torch.zeros(1, 1, n_ch, n_t)).shape[1]
        self.classifier = lf.linear(n_feat, n_cls)

    def forward(self, x):
        return self.classifier(self.features(x))


class ShallowConvNet(nn.Module):
    """ShallowFBCSPNet (Schirrmeister et al. 2017), adapted to 128 Hz."""

    def __init__(self, n_ch, n_t, n_cls, lf: LayerFactory, nf=40, drop=0.5):
        super().__init__()
        p = 0.0 if lf.bayes else drop
        self.features = nn.Sequential(
            lf.conv(1, nf, (1, 13)),
            lf.conv(nf, nf, (n_ch, 1), bias=False),
            nn.BatchNorm2d(nf), Square(), nn.AvgPool2d((1, 35), stride=(1, 7)), SafeLog(), nn.Dropout(p),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_feat = self.features(torch.zeros(1, 1, n_ch, n_t)).shape[1]
        self.classifier = lf.linear(n_feat, n_cls)

    def forward(self, x):
        return self.classifier(self.features(x))


class DeepConvNet(nn.Module):
    """Deep4Net (Schirrmeister et al. 2017), kernel sizes halved for 128 Hz."""

    def __init__(self, n_ch, n_t, n_cls, lf: LayerFactory, drop=0.5):
        super().__init__()
        p = 0.0 if lf.bayes else drop

        def block(cin, cout):
            return [nn.Dropout(p), lf.conv(cin, cout, (1, 5), bias=False), nn.BatchNorm2d(cout), nn.ELU(),
                    nn.MaxPool2d((1, 2))]

        self.features = nn.Sequential(
            lf.conv(1, 25, (1, 5)), lf.conv(25, 25, (n_ch, 1), bias=False), nn.BatchNorm2d(25), nn.ELU(),
            nn.MaxPool2d((1, 2)),
            *block(25, 50), *block(50, 100), *block(100, 200),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_feat = self.features(torch.zeros(1, 1, n_ch, n_t)).shape[1]
        self.classifier = lf.linear(n_feat, n_cls)

    def forward(self, x):
        return self.classifier(self.features(x))


BACKBONES = {"eegnet": EEGNet, "shallow": ShallowConvNet, "deep": DeepConvNet}


def build_net(arch, n_ch, n_t, n_cls, bayes=False, sigma0=0.1):
    return BACKBONES[arch](n_ch, n_t, n_cls, LayerFactory(bayes, sigma0))


def kl_of(net):
    return sum(m.kl() for m in net.modules() if isinstance(m, _BayesMixin))


def set_use_mean(net, flag):
    for m in net.modules():
        if isinstance(m, _BayesMixin):
            m.use_mean = flag


# ----------------------------------------------------------------------------- unified predictor
class Predictor(nn.Module):
    """Wraps one or several nets; `sample_probs(x, S)` returns per-sample class probabilities (S, B, K)."""

    def __init__(self, family, nets, n_samples=30):
        super().__init__()
        self.family = family
        self.nets = nn.ModuleList(nets)
        self.n_samples = n_samples

    def _set_mode(self):
        for net in self.nets:
            net.eval()  # BatchNorm always in inference mode
            if self.family == "mcd":
                for m in net.modules():
                    if isinstance(m, nn.Dropout):
                        m.train()

    def sample_logits(self, x, S=None):
        self._set_mode()
        if self.family == "det":
            return self.nets[0](x).unsqueeze(0)
        if self.family == "ens":
            return torch.stack([n(x) for n in self.nets])
        S = S or self.n_samples
        return torch.stack([self.nets[0](x) for _ in range(S)])

    def sample_probs(self, x, S=None):
        return F.softmax(self.sample_logits(x, S), dim=-1)

    def forward(self, x, S=None):
        """Predictive (posterior-averaged) probabilities, shape (B, K)."""
        return self.sample_probs(x, S).mean(0)
