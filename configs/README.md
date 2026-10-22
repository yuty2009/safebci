# Batch argument lists

Each nonempty line is the argument list for one experiment invocation. These files preserve the parameters,
subject ranges, seeds and output tags used in existing runs.

| Files | Entry point |
|---|---|
| `training/mamem_jobs.txt`, `training/mamem1_jobs.txt` | `experiments.run_safe` |
| `training/review_jobs.txt` | `experiments.run_safe`: P300 split/class-ratio controls and Gaussian exposure controls |
| `training/fullfit_jobs.txt` | `experiments.fullfit_accuracy` |
| `analysis/variants_eegnet_*.txt` | `experiments.batch_variants`: transfer and generator ablations |
| `analysis/variants_mamem1_*.txt` | `experiments.batch_variants`: MAMEM transfer and ablations |
| `analysis/variants_nccls_*.txt` | `experiments.batch_variants`: class-count normalization analyses |

Run the commands from the repository root. The numbered analysis files divide the work into separate batches;
they do not select GPUs. `batch_variants` invokes `analyze_safe` and uses predictions already stored for each tag.

```bash
python -m experiments.batch_variants configs/analysis/variants_eegnet_0.txt
```

The shell launchers in `scripts/` accept lists for a single module. For `fullfit_jobs.txt`, set the module explicitly:

```bash
MODULE=experiments.fullfit_accuracy bash scripts/run_jobs.sh configs/training/fullfit_jobs.txt 2
```

The historical lists split between specific servers are kept outside this repository in the local workspace's
`../local_jobs/machine_splits/`. They retain their original subject ranges and tags.
