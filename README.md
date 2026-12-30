# SafeBCI

Official reproduction code for *Toward Safer BCIs: Learning When Not to Issue a Command via Procedural Artifact Exposure*.

Procedural artifact exposure (PAE) trains a post hoc linear safety monitor to predict when a neural EEG decoder is likely to err. A generic procedural generator corrupts held-out calibration trials without artifact recordings or test artifact models; cross-fitted decoders label each decision as correct or wrong, and a cross-subject linear monitor scores risk from decoder- and signal-level features against a fixed per-user calibration threshold. The same generator can optionally augment decoder training.

## Installation and Configuration

Install the package in editable mode from the repository root (Python 3.10+):

```bash
pip install -e ".[paper]"
```

Copy `configs/paths.example.json` to `configs/paths.local.json` (ignored by Git) and point `data_root` and `results_root` to your raw EEG datasets and output directory. Alternatively, override paths via environment variables:

| Setting | Default | Environment variable |
|---|---|---|
| Raw EEG data root | `~/data/eegdata` | `SAFEBCI_DATA_ROOT` |
| Preprocessed epochs & caches | `<data_root>/safebci/preprocessed` | `SAFEBCI_PREPROCESSED_ROOT` |
| Split monitor/decoder features | `<data_root>/safebci/features` | `SAFEBCI_FEATURES_ROOT` |
| Intermediate trial records (`.npz`) | `<data_root>/safebci/records` | `SAFEBCI_RECORDS_ROOT` |
| External BCI IV-2b test labels | `<data_root>/safebci/external/bciiv2b_labels` | `SAFEBCI_LABELS_2B` |
| Analysis CSVs, tables, figures & reports | `<project>/results` | `SAFEBCI_RESULTS_ROOT` |

Inspect resolved paths without creating directories:

```bash
python -m safebci.config
```

## Reproducing the Paper's Main Results

### 1. Train Cross-Fitted Decoders and Extract Records
Supported datasets (7 paper datasets): `bciiv2a`, `bciiv2b`, `openbmi`, `benchmark`, `mobile_ssvep`, `won2022`, `mobile_erp`.  
Supported decoders (3 backbones): `eegnet`, `shallow`, `deep`.

```bash
# Standard cross-fitted decoders (example: MI-IV2a, EEGNet)
python -m experiments.run_safe --dataset bciiv2a --subjects 1-9 --seeds 0 1 2 \
    --arch eegnet --epochs 600 --lr 2e-3 --tag f_eegnet_2a

# Optional exposure-trained decoder variant
python -m experiments.run_safe --dataset mobile_ssvep --subjects 1-23 --seeds 0 1 2 \
    --arch eegnet --epochs 600 --lr 2e-3 --aug 0.25 --aug_snr_lo 0 --aug_pgain 0 \
    --tag f_eegnet_mssvep_aug
```

Additional P300 block/gap/natural-ratio and Gaussian-generator control runs are listed in `configs/training/review_jobs.txt`.

### 2. Fit Safety Monitors and Compute Metrics

```bash
# LOSO monitor fitting, baseline scoring, and per-condition/pooled metrics
python -m experiments.analyze_safe --tag f_eegnet_2a

# Matched operating points, 20-point risk-coverage grid, calibration, and control monitors
python -m experiments.review_metrics --tags f_eegnet_2a

# Cross-dataset transfer and generator ablations (see configs/analysis/variants_eegnet_*.txt)
python -m experiments.batch_variants configs/analysis/variants_eegnet_0.txt

# Character-level P300 speller replay (Table VI)
python -m experiments.p300_replay --tags f_eegnet_won_blkgnat f_shallow_won_blkgnat f_deep_won_blkgnat

# Single-trial inference latency benchmark (Section VI-B)
python -m experiments.latency --device cpu --threads 1 --tag latency
python -m experiments.latency --device cuda --tag latency
```

### 3. Generate Paper Tables, Figures, and Quoted Numbers

All scripts write by default to `<results_root>/paper/{tables,figs,supp_tables}/` (override with `--out`):

```bash
python paper/make_tables.py                 # Tables IV, V, VI, S8
python paper/make_supp.py                   # Tables S1-S7
python paper/feature_shift.py --tags f_eegnet_2a f_eegnet_2b f_eegnet_obmi f_eegnet_mssvep \
    --names MI-IV2a MI-IV2b MI-OpenBMI SSVEP-Mobile   # Table S9
python paper/make_overview_fig.py           # Fig. 1
python paper/make_figs.py --supp            # Figs. 2, 3, and S1-S4
python paper/make_case_fig.py               # Fig. 4
python paper/paper_numbers.py               # Main-text statistics & Holm tests
python paper/transfer_ablation_numbers.py   # Sections V-F & V-G transfer/ablation numbers
python paper/supplementary_analyses.py      # Severity ablation, threshold reset, expert flags
```

## Repository Structure

| Path | Description |
|---|---|
| `safebci/` | Core package (`data/`, `models/`, `monitor/`, `config.py`, `storage.py`, `utils.py`) |
| `experiments/` | Main training, monitor evaluation, transfer/ablation, P300 replay, and latency entry points |
| `paper/` | Scripts reproducing all paper tables, figures, and reported statistics |
| `configs/` | Path configuration template (`paths.example.json`) and paper batch job lists |
| `scripts/` | Slurm shell launchers for parallel single- and multi-GPU execution |
| `tools/` | Storage inventory and lossless migration utility (`migrate_storage.py`) |
| `tests/` | Unit tests for path isolation, record storage, and migration integrity |

## Tests

```bash
python -m unittest discover -s tests -v
```
