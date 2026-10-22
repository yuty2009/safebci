# SafeBCI

Code for *Toward Safer BCIs: Learning When Not to Issue a Command via Procedural Artifact Exposure*.

Procedural artifact exposure (PAE) trains an error monitor on clean and corrupted calibration trials.
Cross-fitted decoders provide correct/incorrect labels, and a logistic regression monitor combines decoder
features with signal-quality measures across subjects. The rejection threshold is calibrated on clean trials
and kept fixed for testing. The generator can also be used for decoder-training augmentation.

## Installation and data

Run commands from the repository root:

```bash
pip install -e .
```

Set raw dataset locations in `safebci/config.py` (`DATA`). MAMEM loaders additionally require `wfdb`.
Dataset files, cached epochs and experiment outputs are stored separately from the source code.

`SAFEBCI_ROOT` selects the directory containing `cache/` and `results/`. If it is unset, the code uses the
parent of this repository. When that parent has no `cache/` and `~/work/safebci/cache/` exists, it uses
`~/work/safebci` instead. Imports create the selected cache and result directories if needed.

The package sets `KMP_DUPLICATE_LIB_OK=TRUE` only when the variable is unset, for environments where PyTorch
and MKL load separate OpenMP runtimes.

## Running experiments

Train the cross-fitted decoders and save trial predictions and monitor features:

```bash
python -m experiments.run_safe --dataset bciiv2a --subjects 1-9 --seeds 0 1 2 --arch eegnet \
    --epochs 600 --lr 2e-3 --tag f_eegnet_2a
```

Add `--aug 0.25 --aug_snr_lo 0 --aug_pgain 0` for the decoder-exposure variant. The training command writes
one NPZ file per subject and seed under `results/<tag>/`.

Fit the monitors and compare rejection rules:

```bash
python -m experiments.analyze_safe --tag f_eegnet_2a
python -m experiments.review_metrics --tags f_eegnet_2a
```

`analyze_safe` writes condition-level CSV files, risk--coverage curves and a text report. `review_metrics`
computes additional error-detection, matched-operating-point and calibration metrics from the same stored
predictions. Operating points selected with test labels are retrospective comparisons.

For cross-dataset transfer and generator ablations:

```bash
python -m experiments.analyze_safe --tag f_eegnet_2a \
    --train_tags f_eegnet_2b f_eegnet_obmi --xdata_only
python -m experiments.analyze_safe --tag f_eegnet_2a --kinds noise --suffix _noise
```

Training runs for the referenced tags must exist before analysis. Use `--help` on each experiment module
for its full argument list.

Dataset identifiers: `bciiv2a`, `bciiv2b`, `openbmi`, `benchmark`, `mobile_ssvep`, `won2022`, `mobile_erp`,
`mamem_ssvep` (MAMEM dataset 3) and `mamem1_ssvep` (MAMEM dataset 1).
Decoder identifiers: `eegnet`, `shallow`, `deep`.

## Repository layout

| Path | Contents |
|---|---|
| `safebci/data/` | Dataset loaders, procedural artifacts, controlled test perturbations and data splits |
| `safebci/models/` | Neural decoders, Bayesian layers and training functions |
| `safebci/monitor/` | Features, rejection scores, monitor fitting and metrics |
| `experiments/` | Training, evaluation, transfer, replay, latency and stress-test entry points |
| `configs/training/` | Saved argument lists for training and full-fit comparisons |
| `configs/analysis/` | Saved argument lists for transfer and ablation analyses |
| `scripts/` | Bash launchers for parallel and multi-GPU runs |
| `legacy/` | Original uncertainty experiments and accuracy checks, retained under their existing module names |

Additional experiment modules include `fullfit_accuracy`, `p300_replay`, `latency` and `stress_attack`.
The original uncertainty study can be run with `python -m legacy.run_mvp` and analyzed with
`python -m legacy.analyze_mvp`. The `legacy.quick_*` modules run training checks when executed or imported.

## Batch runs

The launchers use `experiments.run_safe` by default. Set `PYTHON` to the Python executable and
`SAFEBCI_ROOT` to the data/output root before using them. Their existing fallbacks are
`~/anaconda3/bin/python` and `~/work/safebci`, respectively.

```bash
export PYTHON=python
export SAFEBCI_ROOT=/path/to/safebci-data
bash scripts/run_jobs.sh configs/training/mamem_jobs.txt 2
bash scripts/run_jobs_gpus.sh configs/training/mamem_jobs.txt 2 1 4
MODULE=experiments.fullfit_accuracy bash scripts/run_jobs.sh configs/training/fullfit_jobs.txt 2
python -m experiments.batch_variants configs/analysis/variants_eegnet_0.txt
```

Training and analysis lists have different arguments; see [configs/README.md](configs/README.md).
The filenames and experiment tags in the saved lists are retained to match existing results.

In the accompanying local workspace, machine-specific task splits and obsolete shell scripts are archived
in `../local_jobs/`. Paper table and figure scripts remain in the workspace's `../scripts/` directory.
