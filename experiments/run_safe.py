"""Safety-monitor experiments: cross-fitted decoders + procedural-artifact exposure.

Per subject x seed:
  1. Calibration data (session T / standing) is split into CAL (20 %, threshold calibration only) and DEV (80 %).
  2. DEV is split into K folds (by trial); decoder k is trained on DEV \\ fold_k. The K decoders form the deployed
     ensemble (a cross-validation ensemble).
  3. META data for the safety monitor: each held-out fold, clean + R procedurally perturbed copies (artgen.py),
     scored by its own out-of-fold decoder; label = decoder is wrong. No test-condition structure is used.
  4. Features of CAL and of every test condition are computed with each of the K decoders.
Predictions are stored in results and features under the data root; the monitor is fitted in experiments/analyze_safe.py.

    python -m experiments.run_safe --dataset bciiv2a --subjects 1-9 --seeds 0 1 2 --tag safe_2a
"""
import argparse
import json
import time
import zlib

import numpy as np

from safebci import config
from safebci.data import artgen, perturb
from safebci.data.protocol import get_data, group_kfold, group_split
from safebci.models.train import DEV, fit_decoder
from safebci.monitor.features import FeatRef, SQRef, model_feats
from safebci.utils import parse_range
from safebci.storage import record_complete, save_record


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="bciiv2a")
    ap.add_argument("--subjects", default="1-9")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--arch", default="eegnet")
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--R", type=int, default=6, help="procedural replicates per held-out trial")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--aug", type=float, default=0.0, help="artifact-exposure fraction during decoder training")
    ap.add_argument("--aug_snr_lo", type=float, default=-6.0)
    ap.add_argument("--aug_pgain", type=float, default=0.2)
    ap.add_argument("--soft_k", type=float, default=0.0, help="severity-calibrated soft targets, SNR scale in dB")
    ap.add_argument("--drop", type=float, default=None, help="override backbone dropout")
    ap.add_argument("--gen", default="procedural", choices=list(artgen.GENERATORS),
                    help="generator of the meta-data corruptions ('gauss': white-noise / scaling control)")
    ap.add_argument("--p300_group", default="trial", choices=["trial", "block"])
    ap.add_argument("--p300_blocks", type=int, default=20)
    ap.add_argument("--p300_test", default="balanced", choices=["balanced", "natural"])
    ap.add_argument("--p300_gap", type=int, default=0, help="epochs dropped at the start of each P300 block")
    ap.add_argument("--skip_existing", action="store_true", help="skip subject/seed pairs whose npz already exists")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    out_dir = config.RESULTS / args.tag
    rec_dir = config.RECORDS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    for subj in parse_range(args.subjects):
        D = get_data(args.dataset, subj, args.p300_group, args.p300_blocks, args.p300_test, args.p300_gap)
        perturb.BAND = D["band"]
        XT, yT, gT, n_cls = D["XT"], D["yT"], D["gT"], D["n_cls"]
        for seed in args.seeds:
            if args.skip_existing and record_complete(rec_dir / f"s{subj}_seed{seed}.npz"):
                continue
            t0 = time.time()
            rng = np.random.default_rng([seed, subj, 7])
            dev_idx, cal_idx = group_split(gT, yT, 0.2, rng)
            sq = SQRef(XT[dev_idx])

            # test conditions (identical for all decoders)
            tests = {"clean": (D["XE"], D["yE"])}
            if D["synthetic"]:
                for name, fam, lvl in perturb.condition_suite()[1:]:
                    r = np.random.default_rng([seed, subj, zlib.crc32(name.encode())])
                    tests[name] = (perturb.apply(D["XE"], fam, lvl, r, D["ctx"]).astype(np.float32), D["yE"])
            tests.update(D["natural"])

            rec = {"cal/y": yT[cal_idx], "cal/sq": sq(XT[cal_idx])}
            if D["artE"] is not None:
                rec["art_clean"] = D["artE"]
            for c, (X, y) in tests.items():
                rec[f"{c}/y"], rec[f"{c}/sq"] = y, sq(X)

            meta_f, meta_sq, meta_y, meta_kind, meta_snr, meta_rep = [], [], [], [], [], []
            per_model = {c: ([], []) for c in ["cal", *tests]}
            folds = group_kfold(gT[dev_idx], yT[dev_idx], args.K, rng)
            rec["folds/pos_frac"] = np.array([yT[dev_idx][ho].mean() for _, ho in folds] + [yT[cal_idx].mean()])
            for k, (tr, ho) in enumerate(folds):
                tr, ho = dev_idx[tr], dev_idx[ho]
                net = fit_decoder(args.arch, XT[tr], yT[tr], n_cls, seed * 100 + k, args.epochs, lr=args.lr, aug=args.aug, band=D["band"],
                          aug_snr_lo=args.aug_snr_lo, aug_pgain=args.aug_pgain, soft_k=args.soft_k)
                fref = FeatRef(net, XT[tr], yT[tr], DEV, n_cls)
                # meta data: held-out fold, clean + R procedural replicates
                for rep in range(args.R + 1):
                    if rep == 0:
                        Xh, kind, snr = XT[ho], np.full(len(ho), "clean", object), np.full(len(ho), np.inf)
                    else:
                        Xh, kind, snr = artgen.GENERATORS[args.gen](XT[ho], np.random.default_rng([seed, subj, k, rep]), D["band"])
                    p, f = model_feats(net, fref, Xh, DEV)
                    meta_f.append(f), meta_sq.append(sq(Xh)), meta_y.append(p.argmax(1) != yT[ho])
                    meta_kind.append(kind), meta_snr.append(snr), meta_rep.append(np.full(len(ho), rep))
                # cal + test conditions
                p, f = model_feats(net, fref, XT[cal_idx], DEV)
                per_model["cal"][0].append(p), per_model["cal"][1].append(f)
                for c, (X, _) in tests.items():
                    p, f = model_feats(net, fref, X, DEV)
                    per_model[c][0].append(p), per_model[c][1].append(f)
            rec.update({"meta/f": np.concatenate(meta_f), "meta/sq": np.concatenate(meta_sq),
                        "meta/wrong": np.concatenate(meta_y), "meta/kind": np.concatenate(meta_kind).astype(str),
                        "meta/snr": np.concatenate(meta_snr), "meta/rep": np.concatenate(meta_rep)})
            for c, (P, Fm) in per_model.items():
                rec[f"{c}/probs"] = np.stack(P)   # (K, N, n_cls)
                rec[f"{c}/f"] = np.stack(Fm)      # (K, N, F)
            save_record(rec_dir / f"s{subj}_seed{seed}.npz", rec)
            accs = {c: (rec[f"{c}/probs"].mean(0).argmax(1) == rec[f"{c}/y"]).mean() for c in tests}
            meta_err = rec["meta/wrong"][rec["meta/rep"] > 0].mean()
            print(f"[{args.dataset} s{subj} seed{seed}] ens acc clean {accs['clean']:.3f} | "
                  + " ".join(f"{c}:{a:.2f}" for c, a in accs.items() if c != "clean")
                  + f" | OOF err clean {rec['meta/wrong'][rec['meta/rep'] == 0].mean():.3f} proc {meta_err:.3f}"
                  + f" ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
