"""Replay candidate provenance and role checks for continuous CI."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import ci_replay


class ReplayGateTest(unittest.TestCase):
    def test_multi_model_report_selects_the_named_preset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected = root / "selected"
            selected.mkdir()
            data = b"bounded model bytes"
            (selected / "compact.s2fp").write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            report = {"schema_version": 1, "recipe": {"settings": {"seed": 11}},
                      "source_sha256": "a" * 64,
                      "models": [{"name": "default", "selected_path": "selected/default.s2fp"},
                                 {"name": "compact", "selected_path": "selected/compact.s2fp",
                                  "selected_sha256": digest, "test_guardrail": False}]}
            metadata = ci_replay._metadata(report, "compact", root)
            self.assertEqual(metadata["selected_sha256"], digest)
            self.assertIs(metadata["test_guardrail"], False)

    def test_selected_path_and_digest_cannot_be_substituted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "selected").mkdir()
            (root / "selected/strict.s2fp").write_bytes(b"model")
            report = {"schema_version": 1, "recipe": {}, "source_sha256": "b" * 64,
                      "models": [{"name": "strict", "selected_path": "../secret",
                                  "selected_sha256": hashlib.sha256(b"model").hexdigest(),
                                  "test_guardrail": True}]}
            with self.assertRaisesRegex(ValueError, "unexpected path"):
                ci_replay._metadata(report, "strict", root)
            report["models"][0]["selected_path"] = "selected/strict.s2fp"
            report["models"][0]["selected_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                ci_replay._metadata(report, "strict", root)

    def test_duplicate_or_unknown_presets_are_rejected(self):
        report = {"schema_version": 1, "recipe": {}, "models": [{"name": "compact"},
                                                                   {"name": "compact"}]}
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "wrong model"):
            ci_replay._metadata(report, "compact", Path(directory))


if __name__ == "__main__":
    unittest.main()
