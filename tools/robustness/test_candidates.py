"""Tests for bounded, tracked PR candidate loading."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import candidates


class CandidateManifestTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.directory = self.root / "models/candidates"
        self.directory.mkdir(parents=True)

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def manifest_entry(target: str, model: bytes, threshold: bytes) -> dict:
        return {"target": target, "model_sha256": hashlib.sha256(model).hexdigest(),
                "thresholds_sha256": hashlib.sha256(threshold).hexdigest()}

    def add_candidate(self, target="fast", model=b"candidate-model", threshold=None):
        if threshold is None:
            threshold = b"".join(value.to_bytes(2, "little") for value in [128] * 8)
        (self.directory / f"{target}.s2fp").write_bytes(model)
        (self.directory / f"{target}.thresholds").write_bytes(threshold)
        self.write_manifest([self.manifest_entry(target, model, threshold)])
        self.track()
        return model, threshold

    def write_manifest(self, entries):
        (self.directory / "manifest.json").write_text(
            json.dumps({"schema_version": 1, "candidates": entries}), encoding="utf-8")

    def track(self):
        subprocess.run(["git", "-C", str(self.root), "add", "models/candidates"], check=True)

    def test_missing_manifest_returns_no_candidates(self):
        self.assertEqual(candidates.load_candidates(self.root), [])

    def test_valid_candidate_returns_validated_bytes_and_metadata(self):
        model, threshold = self.add_candidate()
        loaded = candidates.load_candidates(self.root)
        self.assertEqual(len(loaded), 1)
        candidate = loaded[0]
        self.assertEqual((candidate.target, candidate.model_bytes, candidate.threshold_bytes),
                         ("fast", model, threshold))
        self.assertEqual(candidate.thresholds, (128,) * 8)
        self.assertEqual(candidates.aggregate_metadata(loaded), {
            "schema_version": 1, "candidate_count": 1, "targets": ["fast"],
            "total_model_bytes": len(model), "total_threshold_bytes": 16,
        })

    def test_traversal_like_target_is_rejected(self):
        model, threshold = b"m", b"\0" * 16
        self.write_manifest([self.manifest_entry("../fast", model, threshold)])
        self.track()
        with self.assertRaisesRegex(ValueError, "target"):
            candidates.load_candidates(self.root)

    def test_duplicate_target_is_rejected(self):
        model, threshold = b"m", b"\0" * 16
        (self.directory / "fast.s2fp").write_bytes(model)
        (self.directory / "fast.thresholds").write_bytes(threshold)
        entry = self.manifest_entry("fast", model, threshold)
        self.write_manifest([entry, entry])
        self.track()
        with self.assertRaisesRegex(ValueError, "unique"):
            candidates.load_candidates(self.root)

    def test_digest_mismatch_is_rejected(self):
        self.add_candidate()
        (self.directory / "fast.s2fp").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "digest"):
            candidates.load_candidates(self.root)

    def test_symlink_is_rejected(self):
        model, threshold = b"model", b"\0" * 16
        (self.root / "outside").write_bytes(model)
        (self.directory / "fast.s2fp").symlink_to(self.root / "outside")
        (self.directory / "fast.thresholds").write_bytes(threshold)
        self.write_manifest([self.manifest_entry("fast", model, threshold)])
        self.track()
        with self.assertRaisesRegex(ValueError, "regular files"):
            candidates.load_candidates(self.root)

    def test_untracked_candidate_is_rejected(self):
        self.add_candidate()
        (self.directory / "other.s2fp").write_bytes(b"unlisted")
        with self.assertRaisesRegex(ValueError, "unlisted"):
            candidates.load_candidates(self.root)

    def test_oversize_manifest_and_model_are_rejected(self):
        (self.directory / "manifest.json").write_bytes(b" " * (candidates.MAX_MANIFEST_BYTES + 1))
        self.track()
        with self.assertRaisesRegex(ValueError, "size limit"):
            candidates.load_candidates(self.root)

        (self.directory / "manifest.json").write_text('{"schema_version":1,"candidates":[]}')
        (self.directory / "fast.s2fp").write_bytes(b"x" * (candidates.MAX_MODEL_BYTES + 1))
        threshold = b"\0" * 16
        (self.directory / "fast.thresholds").write_bytes(threshold)
        self.write_manifest([self.manifest_entry("fast", b"ignored", threshold)])
        self.track()
        with self.assertRaisesRegex(ValueError, "size limit"):
            candidates.load_candidates(self.root)

    def test_threshold_length_and_canonical_values_are_enforced(self):
        for threshold, message in ((b"\0" * 15, "exactly 16"),
                                   (b"\x01\x01" + b"\0" * 14, "above 256")):
            with self.subTest(message=message):
                (self.directory / "fast.s2fp").write_bytes(b"m")
                (self.directory / "fast.thresholds").write_bytes(threshold)
                self.write_manifest([self.manifest_entry("fast", b"m", threshold)])
                self.track()
                with self.assertRaisesRegex(ValueError, message):
                    candidates.load_candidates(self.root)

    def test_unexpected_manifest_names_and_more_than_four_candidates_are_rejected(self):
        self.write_manifest([])
        document = json.loads((self.directory / "manifest.json").read_text())
        document["unexpected"] = True
        (self.directory / "manifest.json").write_text(json.dumps(document))
        self.track()
        with self.assertRaisesRegex(ValueError, "unexpected"):
            candidates.load_candidates(self.root)

        self.write_manifest([{"target": "fast", "model_sha256": "0" * 64,
                              "thresholds_sha256": "0" * 64}] * 5)
        self.track()
        with self.assertRaisesRegex(ValueError, "at most four"):
            candidates.load_candidates(self.root)

    def test_malformed_manifest_is_rejected(self):
        (self.directory / "manifest.json").write_text('{"schema_version":')
        self.track()
        with self.assertRaisesRegex(ValueError, "valid UTF-8 JSON"):
            candidates.load_candidates(self.root)


if __name__ == "__main__":
    unittest.main()
