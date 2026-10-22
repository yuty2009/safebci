"""PAE: procedural artifact exposure for safe command issuance in EEG-based BCIs."""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # torch + MKL load two OpenMP runtimes on Windows
