# Configuration and Batch Job Lists

Copy `paths.example.json` to `paths.local.json` (gitignored) to configure local data and result roots, or set `SAFEBCI_PATHS_FILE` / `SAFEBCI_*` environment variables (see the repository [README](../README.md)).

| Files | Entry point | Purpose |
|---|---|---|
| `training/review_jobs.txt` | `experiments.run_safe` | P300 block/gap/natural-ratio controls and Gaussian-generator controls |
| `analysis/variants_eegnet_{0..3}.txt` | `experiments.batch_variants` | Cross-dataset/cross-paradigm transfer and generator ablations (EEGNet) |

Example Slurm execution:

```bash
export PYTHON=python
srun -p <gpu_partition> --gpus=1 --cpus-per-task=4 \
    bash scripts/run_jobs.sh configs/training/review_jobs.txt 1
srun -p cpu --cpus-per-task=4 \
    "$PYTHON" -m experiments.batch_variants configs/analysis/variants_eegnet_0.txt
```
