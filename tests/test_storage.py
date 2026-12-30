"""Small, isolated checks for the storage migration. Does not touch project data."""
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from safebci import config, storage

_spec = importlib.util.spec_from_file_location("migration_tool", REPO / "tools" / "migrate_storage.py")
migration = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(migration)


@contextmanager
def review_directory(prefix):
    parent = Path(tempfile.gettempdir()).resolve()
    directory = parent / f"temporary-{prefix}-{uuid.uuid4().hex}"
    directory.mkdir()
    assert directory.resolve().is_relative_to(parent)
    try:
        yield directory
    finally:
        shutil.rmtree(directory)


class StorageChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = review_directory("storage-review")
        self.root = self.temporary.__enter__()
        self.addCleanup(self.temporary.__exit__, None, None, None)
        self.patches = patch.multiple(config, RESULTS=self.root / "results", FEATURES=self.root / "data" / "features")
        self.patches.start()
        self.addCleanup(self.patches.stop)
        self.path = config.RESULTS / "example" / "s1_seed0.npz"
        self.record = {
            "cal/y": np.array([0, 1], dtype=np.int16),
            "cal/sq": np.array([[1, np.nan], [np.inf, -np.inf]], dtype=np.float32),
            "clean/y": np.array([1, 0], dtype=np.int8),
            "meta/f": np.array([[0.0, 2.0]], dtype=">f4"),
            "meta/kind": np.array(["clean"], dtype=object),
            "meta/wrong": np.array([False]),
            "cal/probs": np.array([[[0.7, 0.3], [0.1, 0.9]]]),
            "cal/f": np.zeros((1, 2, 3), dtype=np.float32),
            "clean/probs": np.array([[[0.2, 0.8], [0.9, 0.1]]]),
            "clean/f": np.ones((1, 2, 3), dtype=np.float32),
            "folds/pos_frac": np.array([0.5, 0.5]),
            "empty": np.empty((0, 3), dtype=np.uint16),
        }

    def assertSameRecord(self, actual):
        self.assertEqual(list(self.record), list(actual))
        for key, expected in self.record.items():
            self.assertEqual(expected.dtype, actual[key].dtype, key)
            self.assertEqual(expected.shape, actual[key].shape, key)
            np.testing.assert_array_equal(expected, actual[key], err_msg=key)

    def writeLegacy(self):
        self.path.parent.mkdir(parents=True)
        np.savez_compressed(self.path, **self.record)

    def test_legacy_and_split_preserve_order_dtypes_and_arrays(self):
        self.writeLegacy()
        self.assertSameRecord(storage.load_record(self.path))
        storage.save_record(self.path, self.record)
        self.assertSameRecord(storage.load_record(self.path))
        self.assertTrue(storage.record_complete(self.path))
        with np.load(self.path, allow_pickle=True) as predictions:
            self.assertFalse(any(storage.is_feature(key) for key in predictions.files))
        with np.load(storage.feature_path(self.path), allow_pickle=True) as features:
            self.assertTrue(all(storage.is_feature(key) for key in features.files))

    def test_missing_features_are_not_silently_skipped(self):
        self.assertFalse(storage.record_complete(self.path))
        storage.save_record(self.path, self.record)
        storage.feature_path(self.path).unlink()
        with self.assertRaises(FileNotFoundError):
            storage.record_complete(self.path)

    def test_missing_manifest_cannot_load_predictions_as_full_record(self):
        storage.save_record(self.path, self.record)
        storage.manifest_path(self.path).unlink()
        with self.assertRaises(FileNotFoundError):
            storage.load_record(self.path)

    def test_modified_feature_file_fails_hash(self):
        storage.save_record(self.path, self.record)
        with storage.feature_path(self.path).open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaises(ValueError):
            storage.load_record(self.path)

    def test_duplicate_legacy_and_external_features_fail(self):
        self.writeLegacy()
        external = storage.feature_path(self.path)
        external.parent.mkdir(parents=True)
        np.savez_compressed(external, **{"meta/f": np.zeros((1, 2))})
        with self.assertRaises(ValueError):
            storage.load_record(self.path)

    def test_feature_destination_cannot_escape_results(self):
        with self.assertRaises(ValueError):
            storage.feature_path(config.RESULTS.parent / "outside.npz")

    def test_mvp_prediction_schema_remains_readable(self):
        self.path.parent.mkdir(parents=True)
        legacy = {"y_val": np.array([0, 1]), "val/probs": np.array([[0.6, 0.4], [0.2, 0.8]])}
        np.savez_compressed(self.path, **legacy)
        actual = storage.load_record(self.path)
        self.assertEqual(list(actual), list(legacy))
        for key in legacy:
            np.testing.assert_array_equal(actual[key], legacy[key])

    def test_json_write_failure_removes_temporary_file(self):
        destination = self.root / "marker.json"
        with patch.object(storage.json, "dump", side_effect=OSError("simulated write failure")):
            with self.assertRaisesRegex(OSError, "simulated write failure"):
                storage.atomic_json(destination, {})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_npz_write_failure_removes_temporary_file(self):
        destination = self.root / "record.npz"
        with patch.object(storage.np, "savez_compressed", side_effect=OSError("simulated write failure")):
            with self.assertRaisesRegex(OSError, "simulated write failure"):
                storage._save_npz(destination, {"test": np.zeros(1)})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_hash_does_not_require_python311_file_digest(self):
        source = self.root / "bytes.bin"
        source.write_bytes(b"abc")
        with patch.object(storage.hashlib, "file_digest", None, create=True):
            self.assertEqual(storage.sha256(source), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_reused_tag_in_new_results_root_cannot_overwrite_original_features(self):
        storage.save_record(self.path, self.record)
        external = storage.feature_path(self.path)
        original_hash = storage.sha256(external)
        other_results = self.root / "results" / "experiments"
        other_path = other_results / "example" / "s1_seed0.npz"
        changed = dict(self.record)
        changed["meta/f"] = self.record["meta/f"] + 100
        with patch.object(config, "RESULTS", other_results):
            with self.assertRaises((ValueError, FileExistsError)):
                storage.save_record(other_path, changed)
        self.assertFalse(other_path.exists())
        self.assertEqual(storage.sha256(external), original_hash)
        self.assertSameRecord(storage.load_record(self.path))

    def test_completed_pair_can_be_rewritten(self):
        storage.save_record(self.path, self.record)
        changed = dict(self.record)
        changed["meta/f"] = self.record["meta/f"] + 3
        storage.save_record(self.path, changed)
        actual = storage.load_record(self.path)
        self.assertEqual(list(actual), list(changed))
        for key in changed:
            self.assertEqual(changed[key].dtype, actual[key].dtype)
            np.testing.assert_array_equal(changed[key], actual[key])


class ConfigChecks(unittest.TestCase):
    def test_import_does_not_create_data_or_results(self):
        with review_directory("config-review") as directory:
            root = Path(directory)
            paths = root / "paths.json"
            paths.write_text(json.dumps({"data_root": str(root / "data")}), encoding="utf-8")
            environment = {key: value for key, value in os.environ.items() if not key.startswith("SAFEBCI_")}
            environment.update(SAFEBCI_PATHS_FILE=str(paths), SAFEBCI_ROOT=str(root / "project"))
            with patch.dict(os.environ, environment, clear=True):
                spec = importlib.util.spec_from_file_location("isolated_config", REPO / "safebci" / "config.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
            self.assertFalse((root / "data").exists())
            self.assertFalse((root / "project").exists())
            self.assertEqual(module.RESULTS, root / "project" / "results")


class MigrationChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = review_directory("migration-review")
        self.root = self.temporary.__enter__()
        self.addCleanup(self.temporary.__exit__, None, None, None)
        self.project, self.data = self.root / "project", self.root / "data"
        self.patches = patch.multiple(config, ROOT=self.project, RESULTS=self.project / "results", DATA_ROOT=self.data,
                                      PREPROCESSED=self.data / "preprocessed", FEATURES=self.data / "features",
                                      LABELS_2B=self.data / "external" / "labels")
        self.patches.start()
        self.addCleanup(self.patches.stop)
        (self.project / "cache" / "2b_labels").mkdir(parents=True)
        np.savez_compressed(self.project / "cache" / "epochs.npz", X=np.arange(24).reshape(2, 3, 4))
        (self.project / "cache" / "2b_labels" / "B0101T.mat").write_bytes(b"official label bytes")
        self.path = config.RESULTS / "example" / "s1_seed0.npz"
        self.path.parent.mkdir(parents=True)
        self.record = {
            "cal/y": np.array([0, 1]), "cal/sq": np.zeros((2, 3)),
            "meta/f": np.ones((2, 4)), "meta/kind": np.array(["clean", "noise"], dtype=object),
            "cal/probs": np.array([[[0.5, 0.5], [0.8, 0.2]]]), "cal/f": np.ones((1, 2, 4)),
            "empty": np.empty((0, 2)),
        }
        np.savez_compressed(self.path, **self.record)
        (self.path.parent / "metrics.csv").write_text("metric,value\naurc,12.3\n", encoding="utf-8")
        (self.project / "latex_v1").mkdir()
        (self.project / "latex_v1" / "main.tex").write_text("frozen manuscript", encoding="utf-8")
        self.original = self.path.read_bytes()
        self.manifest = migration.plan(self.project, "test")

    def assertMigrated(self):
        counts = migration.verify(self.manifest)
        self.assertEqual(counts["cache_files"], 2)
        self.assertEqual(counts["split_records"], 1)
        self.assertFalse((self.project / "cache").exists())
        actual = storage.load_record(self.path)
        self.assertEqual(list(actual), list(self.record))
        for key in self.record:
            np.testing.assert_array_equal(actual[key], self.record[key])
        entry = next(entry for entry in self.manifest["entries"] if entry["kind"] == "split")
        self.assertEqual(Path(entry["backup"]).read_bytes(), self.original)

    def test_apply_and_reapply_are_lossless(self):
        migration.apply(self.manifest)
        self.assertMigrated()
        migration.apply(self.manifest)
        self.assertMigrated()

    def test_resume_after_pair_write_before_manifest(self):
        with patch.object(migration, "write_manifest", side_effect=OSError("simulated interruption")):
            with self.assertRaisesRegex(OSError, "simulated interruption"):
                migration.apply(self.manifest)
        self.assertTrue((self.project / "cache" / "epochs.npz").exists())
        migration.apply(self.manifest)
        self.assertMigrated()

    def test_external_conflict_preserves_source_and_cache(self):
        external = storage.feature_path(self.path)
        external.parent.mkdir(parents=True)
        np.savez_compressed(external, **{"meta/f": np.zeros((1, 1))})
        with self.assertRaises(ValueError):
            migration.apply(self.manifest)
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertTrue((self.project / "cache" / "epochs.npz").exists())

    def test_modified_cache_after_plan_is_not_removed(self):
        original = self.project / "cache" / "epochs.npz"
        original.write_bytes(b"changed after inventory")
        with self.assertRaises(ValueError):
            migration.apply(self.manifest)
        self.assertEqual(original.read_bytes(), b"changed after inventory")

    def test_external_destination_rejected_before_any_copy(self):
        self.manifest["entries"][0]["target"] = str(self.root / "outside.npy")
        with self.assertRaises(ValueError):
            migration.apply(self.manifest)
        self.assertFalse((self.root / "outside.npy").exists())
        self.assertEqual(self.path.read_bytes(), self.original)


if __name__ == "__main__":
    unittest.main(verbosity=2)
