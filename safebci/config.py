"""Paths and global settings for the safe-BCI (uncertainty-aware rejection) experiments."""
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # torch and MKL may load two OpenMP runtimes

# Project root holding cache/ and results/: $SAFEBCI_ROOT, else the parent of the repository (local layout:
# <root>/safebci-main/safebci/config.py), else ~/work/safebci (server, where the code lives in ~/develop/safebci-main).
ROOT = Path(__file__).resolve().parents[2]
if "SAFEBCI_ROOT" in os.environ:
    ROOT = Path(os.environ["SAFEBCI_ROOT"])
elif not (ROOT / "cache").is_dir() and (Path.home() / "work" / "safebci" / "cache").is_dir():
    ROOT = Path.home() / "work" / "safebci"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
CACHE.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

DATA = {
    "bciiv2a": Path("E:/bcicompetition/bci2008/IIa"),
    "bciiv2b": Path("E:/bcicompetition/bci2008/IIb"),
    "bciiv1": Path("E:/bcicompetition/bci2008/I"),
    "openbmi": Path("E:/eegdata/motorimagery/openbmi"),
    "stroke": Path("E:/eegdata/motorimagery/stroke"),
    "won2022": Path("E:/eegdata/p300/Won2022_BIDS"),
    "ern2015": Path("E:/kaggle/ner2015"),
    "epfl_p300": Path("E:/eegdata/p300/EPFL_P300"),
    "eegdenoisenet": Path("E:/eegdata/artifacts/EEGdenoiseNet-master/data"),
    "mobilebci": Path("E:/eegdata/wearable/mobileeeg"),
    "benchmark": Path("E:/eegdata/ssvep/kagglebenchmark"),
    "mamem": Path("E:/eegdata/ssvep/mssvepdb"),
}

SFREQ = 128  # common sampling rate after resampling
