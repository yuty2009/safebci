"""Store predictions in results and derived features under the raw-data root."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from safebci import config


def is_feature(key):
    return key.startswith("meta/") or key.endswith(("/f", "/sq"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_dir(tag):
    """Locate intermediate NPZ records under data_root/records (with legacy results_root fallback)."""
    primary = config.RECORDS / tag
    if primary.is_dir() and any(primary.glob("*.npz")):
        return primary
    legacy = config.RESULTS / tag
    if legacy.is_dir() and any(legacy.glob("*.npz")):
        return legacy
    return primary


def feature_path(path):
    resolved = Path(path).resolve()
    for base in (config.RECORDS.resolve(), config.RESULTS.resolve()):
        if resolved.is_relative_to(base):
            return config.FEATURES / resolved.relative_to(base)
    raise ValueError(f"Record path {resolved} is outside both records_root and results_root")


def manifest_path(path):
    return Path(path).with_suffix(".storage.json")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_manifest(path, keys):
    """Commit the pair last; hashes detect interrupted or mismatched writes."""
    external = feature_path(path)
    atomic_json(manifest_path(path), {
        "version": 1,
        "features": external.relative_to(config.FEATURES).as_posix(),
        "prediction_sha256": sha256(path),
        "feature_sha256": sha256(external),
        "keys": list(keys),
    })


def _read_npz(path):
    with np.load(path, allow_pickle=True) as record:
        return {key: record[key] for key in record.files}


def load_record(path):
    """Load a split record, or an unchanged legacy NPZ. Never substitute missing features."""
    path = Path(path)
    marker = manifest_path(path)
    if not marker.exists():
        record = _read_npz(path)
        if "cal/probs" in record and "meta/f" not in record:
            raise FileNotFoundError(f"Missing storage manifest/features for {path}")
        if any(is_feature(key) for key in record) and feature_path(path).exists():
            raise ValueError(f"Ambiguous legacy and external features without a manifest: {path}")
        return record
    manifest = json.loads(marker.read_text(encoding="utf-8"))
    external = feature_path(path)
    if manifest.get("version") != 1 or manifest["features"] != external.relative_to(config.FEATURES).as_posix():
        raise ValueError(f"Invalid storage manifest: {marker}")
    for source, field in ((path, "prediction_sha256"), (external, "feature_sha256")):
        if sha256(source) != manifest[field]:
            raise ValueError(f"Storage hash mismatch: {source}")
    record, features = _read_npz(path), _read_npz(external)
    if set(record) & set(features):
        raise ValueError(f"Duplicate prediction/feature keys: {path}")
    if any(is_feature(key) for key in record) or any(not is_feature(key) for key in features):
        raise ValueError(f"Misclassified prediction/feature keys: {path}")
    record.update(features)
    if set(record) != set(manifest["keys"]) or len(record) != len(manifest["keys"]):
        raise ValueError(f"Incomplete prediction/feature pair: {path}")
    return {key: record[key] for key in manifest["keys"]}


def record_complete(path):
    if not Path(path).exists():
        return False
    # Loading also validates both hashes and the original schema before a run is skipped.
    load_record(path)
    return True


def _save_npz(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **values)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_record(path, record):
    """Write only storage layout; do not transform arrays or alter their iteration order."""
    path = Path(path)
    external = feature_path(path)
    if external.exists() and (not path.exists() or not manifest_path(path).exists()):
        raise FileExistsError(f"Unpaired features already exist: {external}. Use a distinct feature root or restore the pair.")
    features = {key: value for key, value in record.items() if is_feature(key)}
    predictions = {key: value for key, value in record.items() if not is_feature(key)}
    if not features:
        raise ValueError("Expected a monitor record with features")
    _save_npz(external, features)
    _save_npz(path, predictions)
    write_manifest(path, record)
