"""Reject incomplete or altered replay artifacts before parity comparison."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import compare

BINARIES = {name: "0" * 64 for name in compare.BINARIES}


class CompareTests(unittest.TestCase):
    def test_latest_report_requires_completion_and_matching_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            run = work / "runs/run-001"
            selected = run / "selected"
            selected.mkdir(parents=True)
            model = selected / "default.s2fp"
            golden = selected / "default.golden"
            model.write_bytes(b"model")
            golden_data = bytes(3072 + 8)
            golden.write_bytes(golden_data)
            report = {"schema_version": 1, "recipe": {}, "source_sha256": "a" * 64,
                      "binaries_sha256": BINARIES,
                      "models": [{"name": "default", "selected_path": "selected/default.s2fp",
                                  "selected_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                                  "golden": {"path": "selected/default.golden",
                                             "sha256": hashlib.sha256(golden.read_bytes()).hexdigest()}}]}
            (run / "replay-report.json").write_text(json.dumps(report))
            with self.assertRaises(OSError):
                compare.latest_report(work)
            (run / "complete").write_text("complete\n")
            self.assertEqual(compare.latest_report(work), report)
            report["binaries_sha256"] = {name: digest for name, digest in BINARIES.items()
                                         if name != "model_info"}
            (run / "replay-report.json").write_text(json.dumps(report))
            self.assertEqual(compare.latest_report(work), report)
            golden.write_bytes(b"\x01" + golden_data[1:])
            with self.assertRaisesRegex(ValueError, "golden digest mismatch"):
                compare.latest_report(work)
            golden.write_bytes(golden_data)
            del report["binaries_sha256"]
            (run / "replay-report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "executable digests"):
                compare.latest_report(work)

    def test_symlinked_run_and_empty_artifacts_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "work"
            outside = root / "outside"
            (work / "runs").mkdir(parents=True)
            outside.mkdir()
            (work / "runs/run-001").symlink_to(outside, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "escapes work directory"):
                compare.latest_report(work)
            (work / "runs/run-001").unlink()
            run = work / "runs/run-001"
            selected = run / "selected"
            selected.mkdir(parents=True)
            (run / "complete").write_text("complete\n")
            model = selected / "default.s2fp"
            golden = selected / "default.golden"
            model.write_bytes(b"")
            golden.write_bytes(bytes(3072 + 8))
            report = {"schema_version": 1, "recipe": {}, "source_sha256": "a" * 64,
                      "binaries_sha256": BINARIES, "models": [{"name": "default",
                        "selected_path": "selected/default.s2fp",
                        "selected_sha256": hashlib.sha256(b"").hexdigest(),
                        "golden": {"path": "selected/default.golden",
                                   "sha256": hashlib.sha256(golden.read_bytes()).hexdigest()}}]}
            (run / "replay-report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "selected model has invalid size"):
                compare.latest_report(work)

    def test_empty_models_and_external_artifact_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "runs/run-001"
            run.mkdir(parents=True)
            (run / "complete").write_text("complete\n")
            report = {"schema_version": 1, "recipe": {}, "source_sha256": "a" * 64,
                      "binaries_sha256": BINARIES,
                      "models": []}
            (run / "replay-report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "empty replay report"):
                compare.latest_report(Path(directory))
            outside = Path(directory) / "outside.s2fp"
            outside.write_bytes(b"model")
            report["models"] = [{"name": "default", "selected_path": str(outside),
                                 "selected_sha256": hashlib.sha256(b"model").hexdigest(),
                                 "golden": {"path": "selected/default.golden", "sha256": "b" * 64}}]
            (run / "replay-report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "invalid selected model path"):
                compare.latest_report(Path(directory))

    def test_source_and_measurement_identity_affect_parity_summary(self):
        model = {"name": "default", "base_sha256": "0" * 64, "selected_sha256": "1" * 64,
                 "golden": {"sha256": "2" * 64}, "base_validation": {},
                 "selected_validation": {}, "test": {}, "test_guardrail": True,
                 "base_tuning": {"effective_escapes": 1, "by_mode": {}, "measurement_sha256": "3" * 64},
                 "selected_tuning": {"effective_escapes": 0, "by_mode": {}, "measurement_sha256": "4" * 64}}
        report = {"schema_version": 1, "recipe": {}, "source_sha256": "a" * 64,
                  "binaries_sha256": BINARIES, "models": [model]}
        first = compare.summary(report)
        report["source_sha256"] = "b" * 64
        self.assertNotEqual(first, compare.summary(report))
        report["source_sha256"] = "a" * 64
        model["selected_tuning"]["measurement_sha256"] = "5" * 64
        self.assertNotEqual(first, compare.summary(report))
        with self.assertRaisesRegex(ValueError, "different source code"):
            compare.validate_local_sources([first, {**first, "source_sha256": "b" * 64}])


if __name__ == "__main__":
    unittest.main()
