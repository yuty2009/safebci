"""Single-trial latency of the deployed PAE pipeline (Practical use section).

Per trial: K decoder forward passes (ensemble prediction, penultimate features), S_mc MC-dropout passes per decoder
(batched as S_mc copies of the trial), Mahalanobis distance and feature norm, the 9 signal-quality features
(incl. Riemannian distance) and the logistic-regression monitor, i.e. the 17 mon_noDT features of the paper (no
DSQ/TTA). Decoder weights and the monitor are untrained: latency does not depend on their values. Shapes and the
reference statistics come from subject 1 of each dataset. Reported: median and 95th percentile over --n trials,
for the decoders alone and for decoders + monitor, with and without the MC-dropout feature.

    python -m experiments.latency --device cuda --tag latency
    python -m experiments.latency --device cpu --threads 1 --tag latency
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from safebci import config
from safebci.data.protocol import get_data
from safebci.models.nets import build_net
from safebci.models.train import Normalizer
from safebci.monitor.features import FeatRef, SQRef, _split

DATASETS = [("bciiv2a", "2a"), ("bciiv2b", "2b"), ("openbmi", "obmi"), ("benchmark", "bench"),
            ("mobile_ssvep", "mssvep"), ("won2022", "won"), ("mobile_erp", "merp")]


@torch.no_grad()
def pae_trial(nets, frefs, sqref, mon, x, dev, S_mc):
    """Risk score s(x) and ensemble probabilities for one trial x (C, T)."""
    xt = torch.as_tensor(x[None], device=dev)
    sq = sqref(x[None])                                                  # (1, 9), shared by the K decoders
    P, phis = [], []
    for net, fref in zip(nets, frefs):
        fe, clf = _split(net)
        h = fe(xt)
        z = clf(h)
        p = F.softmax(z, -1)
        top2 = p.topk(2, dim=1).values
        ent = -(p * torch.log(p + 1e-12)).sum(1)
        conf = [1 - top2[:, 0], ent, -(top2[:, 0] - top2[:, 1]), -z.max(1).values, -torch.logsumexp(z, 1)]
        if S_mc:
            for m in net.modules():
                if isinstance(m, nn.Dropout):
                    m.train()
            ps = F.softmax(net(xt.expand(S_mc, *x.shape)), -1)
            net.eval()
            pm = ps.mean(0, keepdim=True)
            mi = (-(pm * torch.log(pm + 1e-12)).sum(1) + (ps * torch.log(ps + 1e-12)).sum(1).mean()).clamp_min(0)
        else:
            mi = torch.zeros(1, device=dev)
        maha, fn = fref(h)
        f = torch.stack(conf + [mi, maha.float(), fn.float()], 1).cpu().numpy()
        phis.append(np.concatenate([f, sq], 1))
        P.append(p)
    phi = np.clip(np.concatenate(phis), -20, 20)
    s = mon.predict_proba(phi)[:, 1].mean()
    return s, torch.stack(P).mean(0)


@torch.no_grad()
def decoders_trial(nets, x, dev):
    xt = torch.as_tensor(x[None], device=dev)
    return torch.stack([F.softmax(net(xt), -1) for net in nets]).mean(0).cpu()


def timeit(fn, X, dev, n_warm=20):
    for i in range(n_warm):
        fn(X[i % len(X)])
    t = []
    for i in range(len(X)):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(X[i])
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t.append(time.perf_counter() - t0)
    return 1e3 * np.median(t), 1e3 * np.percentile(t, 95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--archs", default="eegnet,shallow,deep")
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--S_mc", type=int, default=10)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--tag", default="latency")
    args = ap.parse_args()
    dev = torch.device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    out = config.RESULTS / args.tag
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for name, short in DATASETS:
        d = get_data(name, 1)
        XT, yT, n_cls = d["XT"].astype(np.float32), d["yT"], d["n_cls"]
        C, T = XT.shape[1:]
        Xq = d["XE"][rng.choice(len(d["XE"]), args.n, replace=len(d["XE"]) < args.n)].astype(np.float32)
        sqref = SQRef(XT)
        mon = LogisticRegression(C=0.1).fit(rng.standard_normal((200, 17)), rng.integers(0, 2, 200))
        for arch in args.archs.split(","):
            torch.manual_seed(0)
            nets = [nn.Sequential(Normalizer(XT.mean((0, 2)), XT.std((0, 2)) + 1e-6),
                                  build_net(arch, C, T, n_cls)).to(dev).eval() for _ in range(args.K)]
            frefs = [FeatRef(net, XT, yT, dev, n_cls) for net in nets]
            res = {"decoders": timeit(lambda x: decoders_trial(nets, x, dev), Xq, dev),
                   "pae": timeit(lambda x: pae_trial(nets, frefs, sqref, mon, x, dev, args.S_mc), Xq, dev),
                   "pae_noMC": timeit(lambda x: pae_trial(nets, frefs, sqref, mon, x, dev, 0), Xq, dev)}
            for k, (med, p95) in res.items():
                rows.append(dict(dataset=short, arch=arch, C=C, T=T, n_cls=n_cls, pipeline=k, median_ms=med,
                                 p95_ms=p95))
            print(short, arch, {k: f"{m:.2f}/{p:.2f} ms" for k, (m, p) in res.items()}, flush=True)
    df = pd.DataFrame(rows)
    dname = "cpu%d" % torch.get_num_threads() if dev.type == "cpu" else torch.cuda.get_device_name(dev).replace(" ", "_")
    df.to_csv(out / f"latency_{dname}.csv", index=False)
    print(df.pivot_table(index=["dataset", "arch"], columns="pipeline", values="median_ms").round(2))


if __name__ == "__main__":
    main()
