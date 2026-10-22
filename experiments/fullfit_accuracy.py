"""Cost of cross-fitting in decoder accuracy.

For each subject (one seed), with the same split, seeds and training recipe as experiments/run_safe.py, trains
  full : one decoder on all calibration trials (CAL + DEV, 100 %)
  dev  : one decoder on DEV (80 %), i.e. all data a cross-fitted decoder could see
and compares their test accuracy with the deployed cross-fitted ensemble (K decoders, each on (K-1)/K of DEV, read
from the run_safe npz of --ens_tag). Conditions: clean test trials and, for the mobile datasets, the real
walking/running recordings (synthetic corruptions are not regenerated).

    python -m experiments.fullfit_accuracy --dataset bciiv2a --arch eegnet --epochs 600 --lr 2e-3 \
           --ens_tag f_eegnet_2a --tag fullfit_eegnet_2a
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from safebci import config
from safebci.data import perturb
from safebci.data.protocol import get_data, group_split
from safebci.models.train import DEV, fit_decoder
from safebci.utils import parse_range


@torch.no_grad()
def accuracy(net, X, y, bs=512):
    pred = torch.cat([net(torch.as_tensor(X[i:i + bs], device=DEV)).argmax(1).cpu() for i in range(0, len(X), bs)])
    return float((pred.numpy() == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--subjects", default="1-9")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", default="eegnet")
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--ens_tag", required=True, help="run_safe tag with the cross-fitted ensemble of the same setting")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out_dir = config.RESULTS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    rows = []
    for subj in parse_range(args.subjects):
        t0 = time.time()
        D = get_data(args.dataset, subj)
        perturb.BAND = D["band"]
        XT, yT, gT, n_cls = D["XT"], D["yT"], D["gT"], D["n_cls"]
        rng = np.random.default_rng([args.seed, subj, 7])  # identical to run_safe.py
        dev_idx, _ = group_split(gT, yT, 0.2, rng)
        tests = {"clean": (D["XE"], D["yE"]), **D["natural"]}
        ens = np.load(config.RESULTS / args.ens_tag / f"s{subj}_seed{args.seed}.npz", allow_pickle=True)
        nets = {"full": fit_decoder(args.arch, XT, yT, n_cls, args.seed * 100 + 99, args.epochs, lr=args.lr, band=D["band"]),
                "dev": fit_decoder(args.arch, XT[dev_idx], yT[dev_idx], n_cls, args.seed * 100 + 98, args.epochs,
                                   lr=args.lr, band=D["band"])}
        for c, (X, y) in tests.items():
            assert np.array_equal(ens[f"{c}/y"], y), f"test labels differ from {args.ens_tag} for {c}"
            row = dict(subj=subj, seed=args.seed, cond=c, n_train_full=len(XT), n_train_dev=len(dev_idx),
                       ens=float((ens[f"{c}/probs"].mean(0).argmax(1) == y).mean()))
            for name, net in nets.items():
                row[name] = accuracy(net, X, y)
            rows.append(row)
        pd.DataFrame(rows).to_csv(out_dir / "acc.csv", index=False)
        r = [x for x in rows if x["subj"] == subj and x["cond"] == "clean"][0]
        print(f"[{args.dataset} s{subj}] clean acc  ens {r['ens']:.3f}  full {r['full']:.3f}  dev {r['dev']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    print(df.groupby("cond")[["ens", "full", "dev"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
