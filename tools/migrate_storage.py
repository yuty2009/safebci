"""Inventory, migrate and verify existing SafeBCI caches and mixed NPZ records.

Run plan first and inspect its manifest. apply retains byte-exact original mixed
archives under data_root/cache/safebci/storage_migration/<migration_id>/.
No array is deserialized or recomputed by this tool.
"""
import argparse
import os
import shutil
import sys
import tempfile
import zipfile
import hashlib
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safebci import config
from safebci.storage import atomic_json, feature_path, is_feature, manifest_path, sha256, write_manifest


def checked(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"Path outside the intended directory: {path} (root {root})")
    return path


def members(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or any(not name.endswith(".npy") for name in names):
            raise ValueError(f"Unexpected NPZ members: {path}")
        return {name[:-4]: hashlib.sha256(archive.read(name)).hexdigest() for name in names}


def plan(project, migration_id):
    project = project.resolve()
    if config.RESULTS != project / "results":
        raise ValueError("Select the project results_root before inventorying this workspace")
    entries, preserve = [], []
    for source in sorted((project / "cache").rglob("*")):
        if not source.is_file():
            continue
        relative = source.relative_to(project / "cache")
        if relative.parts[0] == "2b_labels" and source.suffix == ".mat":
            target = config.LABELS_2B / Path(*relative.parts[1:])
        elif len(relative.parts) == 1 and source.suffix == ".npz":
            target = config.PREPROCESSED / relative
        else:
            raise ValueError(f"Unclassified cache file; review before migration: {source}")
        checked(target, config.DATA_ROOT)
        entries.append({"kind": "cache", "source": str(source), "target": str(target),
                        "size": source.stat().st_size, "sha256": sha256(source)})
    for source in sorted(config.RESULTS.rglob("*")):
        if not source.is_file():
            continue
        if source.suffix == ".npz" and not zipfile.is_zipfile(source):
            preserve.append({"path": str(source), "sha256": sha256(source),
                             "classification": "unreadable_npz", "size": source.stat().st_size})
            continue
        hashes = members(source) if source.suffix == ".npz" else {}
        if any(is_feature(key) for key in hashes):
            if manifest_path(source).exists():
                raise ValueError(f"Already split record; use its existing migration manifest: {source}")
            backup = (config.DATA_ROOT / "cache" / "safebci" / "storage_migration" / migration_id
                      / "results" / source.relative_to(config.RESULTS))
            entries.append({"kind": "split", "source": str(source), "target": str(feature_path(source)),
                            "backup": str(backup), "size": source.stat().st_size,
                            "sha256": sha256(source), "members": hashes})
        else:
            preserve.append({"path": str(source), "sha256": sha256(source)})
    for directory in (project / "latex_v1", project / "supplement"):
        preserve.extend({"path": str(path), "sha256": sha256(path)}
                        for path in sorted(directory.rglob("*")) if path.is_file())
    preserve.extend({"path": str(path), "sha256": sha256(path)} for path in sorted(project.iterdir())
                    if path.is_file() and path.suffix in (".zip", ".pdf", ".docx"))
    return {"version": 1, "migration_id": migration_id, "project": str(project),
            "data_root": str(config.DATA_ROOT), "results_root": str(config.RESULTS),
            "entries": entries, "preserve": preserve}


def copy_verified(source, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(target) != expected:
            raise ValueError(f"Refusing to overwrite a different file: {target}")
        return
    if sha256(source) != expected:
        raise ValueError(f"Source changed after inventory: {source}")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copy2(source, temporary)
        if sha256(temporary) != expected:
            raise ValueError(f"Copy hash mismatch: {target}")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def split_zip(source, target, keys, expected, replace=False):
    if target.exists() and members(target) == expected:
        return
    if target.exists() and not replace:
        raise ValueError(f"Refusing to overwrite different external features: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with zipfile.ZipFile(source) as original, zipfile.ZipFile(temporary, "w", allowZip64=True) as output:
            for key in keys:
                name = f"{key}.npy"
                output.writestr(original.getinfo(name), original.read(name))
        if members(temporary) != expected:
            raise ValueError(f"NPY member hashes changed: {target}")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def validate_manifest(manifest):
    if manifest["version"] != 1:
        raise ValueError("Unsupported migration version")
    project = Path(manifest["project"]).resolve()
    if Path(manifest["data_root"]) != config.DATA_ROOT or Path(manifest["results_root"]) != config.RESULTS:
        raise ValueError("Current path configuration differs from the migration plan")
    for entry in manifest["entries"]:
        if entry["kind"] == "cache":
            checked(entry["source"], project / "cache")
            target = checked(entry["target"], config.DATA_ROOT)
            if not (target.is_relative_to(config.PREPROCESSED) or target.is_relative_to(config.LABELS_2B)):
                raise ValueError(f"Invalid cache destination: {target}")
        elif entry["kind"] == "split":
            source = checked(entry["source"], config.RESULTS)
            if Path(entry["target"]) != feature_path(source):
                raise ValueError("Invalid feature destination")
            checked(entry["backup"], config.DATA_ROOT / "cache" / "safebci" / "storage_migration")
        else:
            raise ValueError(f"Unknown migration action: {entry['kind']}")
    return project


def apply(manifest):
    project = validate_manifest(manifest)
    for index, entry in enumerate(manifest["entries"], 1):
        source, target = Path(entry["source"]), Path(entry["target"])
        if entry["kind"] == "cache":
            copy_verified(source, target, entry["sha256"])
        else:
            backup = Path(entry["backup"])
            copy_verified(source, backup, entry["sha256"])
            if source.exists() and sha256(source) != entry["sha256"]:
                expected = {key: value for key, value in entry["members"].items() if not is_feature(key)}
                if members(source) != expected:
                    raise ValueError(f"Unexpected result changed after planning: {source}")
            hashes = entry["members"]
            features = {key: value for key, value in hashes.items() if is_feature(key)}
            predictions = {key: value for key, value in hashes.items() if not is_feature(key)}
            split_zip(backup, target, features, features)
            # Only replace the original after the byte-exact rollback copy exists.
            if not source.exists() or members(source) != predictions:
                split_zip(backup, source, predictions, predictions, replace=True)
            write_manifest(source, hashes)
        if index % 50 == 0:
            print(f"migrated {index}/{len(manifest['entries'])}", flush=True)
    verify(manifest, require_cache_absent=False)
    # Contract only after every destination and every preserved artifact passed.
    for entry in manifest["entries"]:
        if entry["kind"] == "cache":
            source = checked(entry["source"], project / "cache")
            if source.exists():
                if sha256(source) != entry["sha256"] or sha256(entry["target"]) != entry["sha256"]:
                    raise ValueError(f"Cache changed before removal: {source}")
                source.unlink()
    cache = project / "cache"
    if cache.exists():
        for directory in sorted((p for p in cache.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            directory.rmdir()  # fails visibly if an unplanned file appeared
        cache.rmdir()
    return verify(manifest)


def verify(manifest, require_cache_absent=True):
    project = validate_manifest(manifest)
    counts = {"cache_files": 0, "split_records": 0, "npy_members": 0, "preserved_files": 0}
    for entry in manifest["entries"]:
        source, target = Path(entry["source"]), Path(entry["target"])
        if entry["kind"] == "cache":
            if sha256(target) != entry["sha256"] or (require_cache_absent and source.exists()):
                raise ValueError(f"Cache verification failed: {source}")
            counts["cache_files"] += 1
        else:
            if sha256(entry["backup"]) != entry["sha256"]:
                raise ValueError(f"Original backup changed: {source}")
            expected = entry["members"]
            predictions = members(source)
            features = members(target)
            if set(predictions) & set(features) or {**predictions, **features} != expected:
                raise ValueError(f"NPY bytes changed: {source}")
            if any(is_feature(key) for key in predictions) or any(not is_feature(key) for key in features):
                raise ValueError(f"Incorrect split: {source}")
            marker = json.loads(manifest_path(source).read_text(encoding="utf-8"))
            if (marker.get("version") != 1 or marker["features"] != target.relative_to(config.FEATURES).as_posix()
                    or marker["keys"] != list(expected) or marker["prediction_sha256"] != sha256(source)
                    or marker["feature_sha256"] != sha256(target)):
                raise ValueError(f"Invalid pair manifest: {source}")
            counts["split_records"] += 1
            counts["npy_members"] += len(expected)
    for item in manifest["preserve"]:
        checked(item["path"], project)
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError(f"Preserved result/manuscript changed: {item['path']}")
        counts["preserved_files"] += 1
    if require_cache_absent and (project / "cache").exists():
        raise ValueError("Unplanned files remain in project cache")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "apply", "verify"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=config.ROOT)
    parser.add_argument("--migration-id", default="2026-11-28")
    args = parser.parse_args()
    if args.action == "plan":
        if args.manifest.exists():
            raise FileExistsError(f"Keep the original inventory: {args.manifest}")
        inventory = plan(args.project_root, args.migration_id)
        atomic_json(args.manifest, inventory)
        print(json.dumps({"planned_files": len(inventory["entries"]), "preserved_files": len(inventory["preserve"])}, indent=2))
    else:
        inventory = json.loads(args.manifest.read_text(encoding="utf-8"))
        counts = apply(inventory) if args.action == "apply" else verify(inventory)
        atomic_json(args.manifest.with_suffix(f".{args.action}.json"), counts)
        print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
