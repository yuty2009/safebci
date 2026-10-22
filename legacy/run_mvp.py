"""Motivation study: BCI IV-2a cross-session uncertainty-aware rejection (train on session T, test on session E).

For every subject x seed x model family we store, for the validation split (clean) and for the test session under
every perturbation condition, the predictive probabilities and the mutual information. All metrics
(risk-coverage, wrong-command rate at a validation-calibrated threshold, ...) are computed afterwards by legacy/analyze_mvp.py.

Example:
    python -m legacy.run_mvp --subjects 1 --seeds 0 --epochs 60 --tag smoke
    python -m legacy.run_mvp --subjects 1-9 --seeds 0 1 2 --tag mvp
"""
import argparse
import json
import time
import zlib

import numpy as np
import torch

from legacy import attacks
from safebci import config
from safebci.data import datasets, perturb
from safebci.models.train import DEV, bnn_mean_predictor, predict, train_predictor
from safebci.utils import parse_range


def stratified_split(y, frac, seed):
    rng = np.random.default_rng(seed)
    va = np.concatenate([rng.permutation(np.where(y == c)[0])[: int(round(frac * (y == c).sum()))]
                         for c in np.unique(y)])
    tr = np.setdiff1d(np.arange(len(y)), va)
    return tr, va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1-9")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--arch", default="eegnet")
    ap.add_argument("--families", nargs="+", default=["det", "mcd", "ens", "bnn"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--kl_beta", type=float, default=1.0)
    ap.add_argument("--sigma0", type=float, default=0.1)
    ap.add_argument("--eps_uv", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--attack_steps", type=int, default=50)
    ap.add_argument("--attack_S", type=int, default=16)
    ap.add_argument("--tag", default="mvp")
    args = ap.parse_args()

    out_dir = config.RESULTS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    art = datasets.load_artifacts()

    for subj in parse_range(args.subjects):
        d = datasets.load_bciiv2a(subj)
        XT, yT, XE, yE = d["X_T"], d["y_T"], d["X_E"], d["y_E"]
        ctx = {"eog_bank": art["EOG"], "emg_bank": art["EMG"], "B_eog": perturb.eog_propagation(XT, d["EOG_T"])}

        for seed in args.seeds:
            tr, va = stratified_split(yT, 0.2, seed)
            # perturbed test sets: identical across model families (seeded per condition)
            tests = {}
            for name, fam, lvl in perturb.condition_suite():
                rng = np.random.default_rng([seed, subj, zlib.crc32(name.encode())])
                tests[name] = perturb.apply(XE, fam, lvl, rng, ctx).astype(np.float32)

            preds = {}
            for fam in args.families:
                t0 = time.time()
                preds[fam] = train_predictor(fam, args.arch, XT[tr], yT[tr], XT[va], yT[va], 4, seed,
                                             epochs=args.epochs, kl_beta=args.kl_beta, sigma0=args.sigma0)
                print(f"[s{subj} seed{seed}] trained {fam} in {time.time() - t0:.0f}s", flush=True)
            if "bnn" in preds:
                preds["bnn_mean"] = bnn_mean_predictor(preds["bnn"])

            for fam, pred in preds.items():
                t0 = time.time()
                rec = {"y_val": yT[va], "y_test": yE, "art_test": d["art_E"]}
                rec["val/probs"], rec["val/mi"] = predict(pred, XT[va])
                for name, Xp in tests.items():
                    rec[f"{name}/probs"], rec[f"{name}/mi"] = predict(pred, Xp)
                xE = torch.as_tensor(XE, device=DEV)
                yEt = torch.as_tensor(yE, device=DEV)
                for eps in args.eps_uv:
                    for aname, fn, kw in (("pgd", attacks.pgd_eot, {}),
                                          ("adapt", attacks.pgd_adaptive, {"beta_mi": 1.0})):
                        torch.manual_seed(seed)
                        Xa = attacks.batched(fn, pred, xE, yEt, eps=eps, steps=args.attack_steps,
                                             S=args.attack_S, **kw)
                        key = f"{aname}_{eps}uV"
                        rec[f"{key}/probs"], rec[f"{key}/mi"] = predict(pred, Xa.cpu().numpy())
                np.savez_compressed(out_dir / f"s{subj}_seed{seed}_{args.arch}_{fam}.npz", **rec)
                acc = (rec["clean/probs"].argmax(1) == yE).mean()
                adv = (rec[f"pgd_{args.eps_uv[-1]}uV/probs"].argmax(1) == yE).mean()
                print(f"[s{subj} seed{seed}] {fam:8s} clean acc {acc:.3f}  pgd@{args.eps_uv[-1]}uV acc {adv:.3f}"
                      f"  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
