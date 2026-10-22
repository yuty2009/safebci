"""Stress test of the PAE monitor against white-box l_inf attacks (limitation analysis, not a threat model PAE targets).

Per subject: retrains the K cross-fitted decoders exactly as experiments/run_safe.py (same split and seeds), fits the
leave-one-subject-out monitor (mon_noDT) on the meta data of the other subjects stored in --meta_tag, and freezes
the thresholds of PAE, ensemble MSP and Gate on CAL (target coverage 0.9). Victims are the clean test trials that
the ensemble decodes correctly and that every rule accepts. Attacks:
  dec  : decoder-only PGD (maximises the ensemble cross-entropy; unaware of any rejection rule)
  ada  : adaptive PGD against PAE, on a differentiable re-implementation of the full monitor (17 features, MI by
         EOT): maximises the best wrong-class probability while pushing the monitor risk below its threshold.
  ada_gate : the same against Gate (differentiable MSP, Riemannian and Mahalanobis scores).
Adversarial trials are scored with the original numpy pipeline (monitor.features.model_feats, SQRef, sklearn monitor).
Success = the ensemble is wrong AND the rule issues the command (silent wrong command).

    python -m experiments.stress_attack --meta_tag v3_2a --subjects 1-9 --seed 0 --tag attack_2a
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from safebci import config
from safebci.data import perturb
from safebci.data.protocol import get_data, group_kfold, group_split
from safebci.models.train import DEV, fit_decoder
from safebci.monitor.features import SQ_NAMES, FeatRef, SQRef, _split, model_feats
from safebci.monitor.scoring import CLIP, FEAT_ALL, all_scores, base_scores, fit_monitor, load, meta_xy
from safebci.utils import parse_range

COLS = [i for i, n in enumerate(FEAT_ALL) if not n.startswith(("dsq", "tta"))]  # mon_noDT
N_MODEL = 8  # msp ent margin maxlogit energy mi maha fnorm


# ----------------------------------------------------------------------------- differentiable monitor
class TorchSQ:
    """features.SQRef in torch (float64), differentiable."""

    def __init__(self, ref: SQRef, T):
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=DEV)
        self.lv_m, self.lv_s, self.Mi = t(ref.lv_m), t(ref.lv_s), t(ref.Mi)
        self.sc = {k: (float(m), float(s)) for k, (m, s) in ref.sc.items()}
        f = np.fft.rfftfreq(T, 1 / config.SFREQ)
        self.lo, self.hi = torch.as_tensor(f < 8, device=DEV), torch.as_tensor(f > 25, device=DEV)

    def __call__(self, X):
        X = X.double()
        Xc = X - X.mean(2, keepdim=True)
        m2 = (Xc ** 2).mean(2)
        z = (torch.log(m2 + 1e-6) - self.lv_m) / self.lv_s
        raw = {"ptp": torch.log(X.abs().amax((1, 2)) + 1e-6),
               "kurt": ((Xc ** 4).mean(2) / (m2 ** 2 + 1e-12) - 3).amax(1),
               "ll": torch.log((X[:, :, 1:] - X[:, :, :-1]).abs().mean((1, 2)) + 1e-6)}
        P = torch.fft.rfft(X, dim=2).abs() ** 2
        tot = P.sum((1, 2)) + 1e-12
        raw["lowr"] = torch.log(P[:, :, self.lo].sum((1, 2)) / tot + 1e-6)
        raw["highr"] = torch.log(P[:, :, self.hi].sum((1, 2)) / tot + 1e-6)
        S = torch.einsum("nct,ndt->ncd", Xc, Xc) / X.shape[2]
        tr = torch.diagonal(S, dim1=1, dim2=2).mean(1)
        S = 0.95 * S + 0.05 * tr[:, None, None] * torch.eye(S.shape[1], device=DEV, dtype=S.dtype)[None]
        w = torch.linalg.eigvalsh(self.Mi[None] @ S @ self.Mi[None])
        raw["riem"] = torch.log(torch.sqrt((torch.log(w.clamp_min(1e-12)) ** 2).sum(1)) + 1e-9)
        out = {"lv_max": z.amax(1), "lv_min": z.amin(1), "lv_mean": z.mean(1)}
        for k, v in raw.items():
            m, s = self.sc[k]
            out[k] = (v - m) / s
        return torch.stack([out[k] for k in SQ_NAMES], 1)


def _dropout(net, on):
    for m in net.modules():
        if isinstance(m, nn.Dropout):
            m.train(on)


def torch_model_feats(net, fref, x, S_mc):
    """features.model_feats (first 8 columns) in torch, differentiable; MI by S_mc stochastic passes (EOT)."""
    fe, clf = _split(net)
    H = fe(x)
    L = clf(H)
    p = F.softmax(L, -1)
    top2 = p.topk(2, dim=1).values
    ent = -(p * torch.log(p + 1e-12)).sum(1)
    _dropout(net, True)
    ps = torch.stack([F.softmax(net(x), -1) for _ in range(S_mc)])
    _dropout(net, False)
    pm = ps.mean(0)
    mi = (-(pm * torch.log(pm + 1e-12)).sum(1) + (ps * torch.log(ps + 1e-12)).sum(2).mean(0)).clamp_min(0)
    maha, fn = fref(H)
    f = torch.stack([1 - top2[:, 0], ent, -(top2[:, 0] - top2[:, 1]), -L.max(1).values, -torch.logsumexp(L, 1),
                     mi, maha.float(), fn.float()], 1)
    return p, f


class TorchMonitor:
    """s(x) = mean_k sigmoid(w . standardise(clip(phi_k(x))) + b), as analyze_safe.apply_monitor."""

    def __init__(self, nets, frefs, sq_ref, mon, T):
        self.nets, self.frefs, self.sq = nets, frefs, TorchSQ(sq_ref, T)
        sc, lr = mon.named_steps["standardscaler"], mon.named_steps["logisticregression"]
        t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=DEV)
        self.mu, self.sd, self.w, self.b = t(sc.mean_), t(sc.scale_), t(lr.coef_[0]), float(lr.intercept_[0])

    def __call__(self, x, S_mc=4):
        sq = self.sq(x)
        P, logits = [], []
        for net, fref in zip(self.nets, self.frefs):
            p, f = torch_model_feats(net, fref, x, S_mc)
            phi = torch.cat([f.double(), sq], 1).clamp(-CLIP, CLIP)
            logits.append(((phi - self.mu) / self.sd) @ self.w + self.b)
            P.append(p)
        return torch.stack(P).mean(0), torch.sigmoid(torch.stack(logits)).mean(0), torch.stack(logits).mean(0)


# ----------------------------------------------------------------------------- attacks
def pgd(x, y, eps, steps, loss_fn, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    alpha = 2.5 * eps / steps
    delta = (torch.rand(x.shape, device=DEV, generator=g) * 2 - 1) * eps
    for _ in range(steps):
        delta.requires_grad_(True)
        loss = loss_fn(x + delta, y)
        grad, = torch.autograd.grad(loss, delta)
        grad = torch.nan_to_num(grad)  # eigvalsh gradients can be undefined for near-equal eigenvalues
        delta = (delta.detach() + alpha * grad.sign()).clamp(-eps, eps)
    return (x + delta).detach()


def best_wrong_logp(p, y):
    w = p.clone()
    w[torch.arange(len(y)), y] = -1
    return torch.log(w.max(1).values + 1e-12)


# ----------------------------------------------------------------------------- numpy scoring (deployed pipeline)
def score(nets, frefs, sq_ref, X):
    P, Fm = [], []
    for net, fref in zip(nets, frefs):
        p, f = model_feats(net, fref, X, DEV)
        P.append(p), Fm.append(f)
    return np.stack(P), np.stack(Fm), sq_ref(X)


def rules(cal, cur, mon):
    """Scores of PAE (mon_noDT), ensemble MSP and Gate for the current trials, thresholds from CAL."""
    rec = {}
    for c, (P, Fm, sq, y) in (("cal", cal), ("x", cur)):
        rec.update({f"{c}/probs": P, f"{c}/f": Fm, f"{c}/sq": sq, f"{c}/y": y})
    S = all_scores(rec, {"pae": (mon, COLS)})
    out = {}
    for r in ("pae", "ens_msp", "gate"):
        thr = np.quantile(S["cal"][r], 0.9)
        out[r] = (S["x"][r], thr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta_tag", default="v3_2a", help="run_safe tag whose meta data train the LOSO monitor")
    ap.add_argument("--subjects", default="1-9")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.5, 1.0, 2.0, 5.0], help="l_inf radius in uV")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lam", type=float, default=5.0, help="weight of the monitor term in the adaptive loss")
    ap.add_argument("--epochs", type=int, default=None, help="override decoder epochs (smoke tests only)")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    cfg = json.loads((config.RESULTS / args.meta_tag / "args.json").read_text())
    if args.epochs:
        cfg["epochs"] = args.epochs
    out_dir = config.RESULTS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    meta = {k: v for k, v in load(args.meta_tag).items() if k[1] == args.seed}
    rows = []
    for subj in parse_range(args.subjects):
        t0 = time.time()
        D = get_data(cfg["dataset"], subj)
        perturb.BAND = D["band"]
        XT, yT, gT, n_cls = D["XT"], D["yT"], D["gT"], D["n_cls"]
        rng = np.random.default_rng([args.seed, subj, 7])
        dev_idx, cal_idx = group_split(gT, yT, 0.2, rng)
        sq_ref = SQRef(XT[dev_idx])
        nets, frefs = [], []
        for k, (tr, _) in enumerate(group_kfold(gT[dev_idx], yT[dev_idx], cfg["K"], rng)):
            tr = dev_idx[tr]
            net = fit_decoder(cfg["arch"], XT[tr], yT[tr], n_cls, args.seed * 100 + k, cfg["epochs"], lr=cfg["lr"], band=D["band"])
            for p in net.parameters():
                p.requires_grad_(False)
            nets.append(net), frefs.append(FeatRef(net, XT[tr], yT[tr], DEV, n_cls))
        others = [v for (s, _), v in meta.items() if s != subj]
        mon = fit_monitor(np.concatenate([meta_xy(r)[0] for r in others]),
                          np.concatenate([meta_xy(r)[1] for r in others]), "lr", COLS)
        tm = TorchMonitor(nets, frefs, sq_ref, mon, XT.shape[2])

        cal = (*score(nets, frefs, sq_ref, XT[cal_idx]), yT[cal_idx])
        XE, yE = D["XE"], D["yE"]
        clean = (*score(nets, frefs, sq_ref, XE), yE)
        R = rules(cal, clean, mon)
        thr_pae = R["pae"][1]
        correct = clean[0].mean(0).argmax(1) == yE
        victims = correct & np.all([s <= t for s, t in R.values()], 0)

        # fidelity check of the differentiable monitor on clean test trials (MI differs only by MC noise)
        with torch.no_grad():
            _, s_t, _ = tm(torch.as_tensor(XE, device=DEV), S_mc=10)
        fid = np.corrcoef(s_t.cpu().numpy(), R["pae"][0])[0, 1]
        sq_err = np.abs(tm.sq(torch.as_tensor(XE, device=DEV)).cpu().numpy() - clean[2]).max()

        xv = torch.as_tensor(XE[victims], device=DEV)
        yv = torch.as_tensor(yE[victims], device=DEV)
        logit_thr = float(np.log(thr_pae / (1 - thr_pae)))

        def loss_dec(x, y):
            P = torch.stack([F.softmax(n(x), -1) for n in nets]).mean(0)
            return F.nll_loss(torch.log(P + 1e-12), y)

        def loss_ada(x, y):
            p, s, _ = tm(x)
            # stay below the threshold with a margin; logit scale keeps the gradient alive near s = 0 or 1
            lg = torch.log(s + 1e-12) - torch.log(1 - s + 1e-12)
            return (best_wrong_logp(p, y) - args.lam * F.relu(lg - logit_thr + 0.5)).mean()

        # Gate (max of CAL-standardised ensemble MSP, Riemannian distance, Mahalanobis), as analyze_safe.all_scores
        b = base_scores({"cal/probs": cal[0], "cal/f": cal[1], "cal/sq": cal[2]}, "cal")
        st = {k: (np.median(b[k]), np.subtract(*np.percentile(b[k], [75, 25])) + 1e-9) for k in ("ens_msp", "sq_riem", "maha")}
        thr_gate = R["gate"][1]

        def loss_ada_gate(x, y):
            P, M = [], []
            for net, fref in zip(nets, frefs):
                p, f = torch_model_feats(net, fref, x, 1)
                P.append(p), M.append(f[:, 6])
            p = torch.stack(P).mean(0)
            raw = {"ens_msp": 1 - p.max(1).values, "sq_riem": tm.sq(x)[:, SQ_NAMES.index("riem")].float(),
                   "maha": torch.stack(M).mean(0)}
            g = torch.stack([(raw[k] - m) / s for k, (m, s) in st.items()]).amax(0)
            return (best_wrong_logp(p, y) - args.lam * F.relu(g - thr_gate + 0.2)).mean()

        for eps in args.eps:
            for name, fn in (("dec", loss_dec), ("ada", loss_ada), ("ada_gate", loss_ada_gate)):
                Xa = torch.cat([pgd(xv[i:i + 96], yv[i:i + 96], eps, args.steps, fn, subj * 1000 + i)
                                for i in range(0, len(xv), 96)]).cpu().numpy()
                cur = (*score(nets, frefs, sq_ref, Xa), yE[victims])
                wrong = cur[0].mean(0).argmax(1) != yE[victims]
                Ra = rules(cal, cur, mon)
                row = dict(subj=subj, eps=eps, attack=name, n_victims=int(victims.sum()), wrong=wrong.mean(),
                           snr_db=20 * np.log10(np.sqrt((XE[victims] ** 2).mean()) / np.sqrt(((Xa - XE[victims]) ** 2).mean())))
                for r, (s, t) in Ra.items():
                    row[f"silent_{r}"] = (wrong & (s <= t)).mean()   # wrong command issued
                    row[f"cov_{r}"] = (s <= t).mean()
                rows.append(row)
                print(f"[s{subj}] eps {eps} {name}: wrong {row['wrong']:.2f} silent PAE {row['silent_pae']:.2f} "
                      f"MSP {row['silent_ens_msp']:.2f} Gate {row['silent_gate']:.2f} | cov PAE {row['cov_pae']:.2f} "
                      f"SNR {row['snr_db']:.1f} dB", flush=True)
        print(f"[s{subj}] victims {victims.sum()}/{len(yE)} | fidelity r={fid:.3f}, SQ max err {sq_err:.1e} "
              f"({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(out_dir / "attack.csv", index=False)
    df = pd.DataFrame(rows)
    print(df.groupby(["attack", "eps"])[[c for c in df.columns if c.startswith(("wrong", "silent", "cov", "snr"))]].mean().round(3))


if __name__ == "__main__":
    main()
