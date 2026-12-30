"""Configurable data and result locations. Importing this module creates no directories."""
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("SAFEBCI_ROOT", REPO.parent)).expanduser().resolve()
PATHS_FILE = Path(os.environ.get("SAFEBCI_PATHS_FILE", REPO / "configs" / "paths.local.json")).expanduser()
if "SAFEBCI_PATHS_FILE" in os.environ and not PATHS_FILE.is_file():
    raise FileNotFoundError(f"Path configuration not found: {PATHS_FILE}")
_paths = json.loads(PATHS_FILE.read_text(encoding="utf-8")) if PATHS_FILE.is_file() else {}


def _path(key, default, base):
    value = Path(os.environ.get(f"SAFEBCI_{key.upper()}", _paths.get(key, default))).expanduser()
    return (value if value.is_absolute() else base / value).resolve()


DATA_ROOT = _path("data_root", Path.home() / "data" / "eegdata", PATHS_FILE.resolve().parent)
RESULTS = _path("results_root", ROOT / "results", ROOT)
PREPROCESSED = _path("preprocessed_root", "safebci/preprocessed", DATA_ROOT)
CACHE = PREPROCESSED  # retained for dataset-loader callers
FEATURES = _path("features_root", "safebci/features", DATA_ROOT)
RECORDS = _path("records_root", "safebci/records", DATA_ROOT)
LABELS_2B = _path("labels_2b", "safebci/external/bciiv2b_labels", DATA_ROOT)

_datasets = {
    "bciiv2a": "motorimagery/bciiv2a",
    "bciiv2b": "motorimagery/bciiv2b",
    "bciiv1": "motorimagery/bciiv1",
    "openbmi": "motorimagery/openbmi",
    "stroke": "motorimagery/stroke",
    "won2022": "p300/Won2022_BIDS",
    "ern2015": "errp/ner2015",
    "epfl_p300": "p300/EPFL_P300",
    "eegdenoisenet": "safebci/artifacts/EEGdenoiseNet-master/data",
    "mobilebci": "wearable/mobileeeg",
    "benchmark": "ssvep/kagglebenchmark",
    "mamem": "ssvep/mssvepdb",
}
_datasets.update(_paths.get("datasets", {}))
DATA = {key: (Path(value).expanduser() if Path(value).expanduser().is_absolute()
              else DATA_ROOT / value).resolve() for key, value in _datasets.items()}

for _name, _directory in (("preprocessed_root", PREPROCESSED), ("features_root", FEATURES),
                          ("records_root", RECORDS), ("labels_2b", LABELS_2B)):
    if not _directory.is_relative_to(DATA_ROOT) or _directory == DATA_ROOT:
        raise ValueError(f"{_name} must be a subdirectory of data_root: {_directory}")
    if _directory.is_relative_to(ROOT) or _directory.is_relative_to(REPO):
        raise ValueError(f"{_name} must be outside the project and code: {_directory}")
    if _directory.is_relative_to(RESULTS) or RESULTS.is_relative_to(_directory):
        raise ValueError(f"{_name} overlaps results_root: {_directory}")

SFREQ = 128


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", action="store_true", help="print the resolved result directory")
    args = parser.parse_args()
    if args.results_root:
        print(RESULTS)
    else:
        print(json.dumps({"data_root": str(DATA_ROOT), "preprocessed_root": str(PREPROCESSED),
                          "features_root": str(FEATURES), "records_root": str(RECORDS),
                          "labels_2b": str(LABELS_2B), "results_root": str(RESULTS)}, indent=2))
