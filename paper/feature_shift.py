"""How corruption moves the decoder's representation: per condition, mean accuracy, MSP, max logit, feature norm (z)
and Mahalanobis distance (z) over subjects, seeds and the K cross-fitted decoders. Writes a LaTeX table for the paper.
    python scripts/feature_shift.py --tags f_eegnet_2a f_eegnet_2b f_eegnet_obmi f_eegnet_mssvep --names IV-2a IV-2b OpenBMI "Mobile SSVEP"
"""
import argparse
import collections
import glob
from pathlib import Path

import numpy as np

from _paths import PAPER_RESULTS, config
from safebci.storage import load_record, record_dir

# model-feature columns (features.MODEL_NAMES), oriented so that larger = less trustworthy
MSP, MAXLOGIT, MAHA, FNORM = 0, 3, 6, 7
CONDS = [("clean", "Clean"), ("eog_-6dB", "EOG $-6$ dB"), ("emg_0dB", "EMG 0 dB"), ("npp_100uV", "Pulses 100 $\\mu$V"),
         ("drop_5ch", "5 ch. lost"), ("walk0.8", "Walk 0.8 m/s"), ("walk1.6", "Walk 1.6 m/s"), ("run2.0", "Run 2.0 m/s")]


def shift(tag):
    rows = collections.defaultdict(list)
    for f in sorted(glob.glob(str(record_dir(tag) / "s*_seed*.npz"))):
        z = load_record(f)
        for c, _ in CONDS:
            if c + "/f" not in z:
                continue
            F, P, y = z[c + "/f"], z[c + "/probs"].mean(0), z[c + "/y"]
            rows[c].append([100 * (P.argmax(1) == y).mean(), 100 * (1 - F[..., MSP].mean()), -F[..., MAXLOGIT].mean(),
                            F[..., FNORM].mean(), F[..., MAHA].mean()])
    return {c: np.mean(v, 0) for c, v in rows.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--out", default=str(PAPER_RESULTS / "tables" / "shift.tex"))
    args = ap.parse_args()
    body = []
    for tag, name in zip(args.tags, args.names):
        s = shift(tag)
        lines = [f" & {lbl} & {v[0]:.1f} & {v[1]:.1f} & {v[2]:.1f} & {v[3]:.1f} & {v[4]:.1f} \\\\"
                 for c, lbl in CONDS if c in s for v in [s[c]]]
        lines[0] = name + lines[0]
        print("\n".join(lines))
        body.append("\n".join(lines))
    tex = ("\\begin{table}[!t]\n\\centering\n\\caption{Corruption makes the decoder more confident while it becomes less "
           "accurate (EEGNet; mean over subjects, seeds and the five cross-fitted decoders). MSP and accuracy in \\%; "
           "$\\|h\\|$ and Maha.: log feature norm and log Mahalanobis distance of the penultimate representation, z-scored "
           "against the training folds. MI-IV2b has 3 channels, so at most 2 are lost. SSVEP-Mobile: clean $=$ standing.}\n\\label{tab:shift}\n\\setlength{\\tabcolsep}{2.5pt}\n"
           "\\begin{tabular}{llccccc}\n\\toprule\nData & Condition & Acc & MSP & Max logit & $\\|h\\|$ & Maha. \\\\\n\\midrule\n"
           + "\n\\midrule\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tex, encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
