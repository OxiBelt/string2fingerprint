"""The installer recomputes the holdout gate from the detailed reports."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import install_replay

RESULTS = Path(__file__).resolve().parents[1] / "qualification/results"


class InstallerGateTests(unittest.TestCase):
    def test_failed_rollback_keeps_original_model_backup_for_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory)
            (models / "default.s2fp").write_bytes(b"old-model")
            (models / "default.golden").write_bytes(b"old-golden")
            replace = os.replace
            calls = 0

            def fail_second_and_rollback(source, destination):
                nonlocal calls
                calls += 1
                if calls in (2, 3):
                    raise OSError("injected replacement or rollback failure")
                return replace(source, destination)

            with (mock.patch.object(install_replay, "verified_artifacts",
                                    return_value=(b"new-model", b"new-golden")),
                  mock.patch.object(install_replay.os, "replace",
                                    side_effect=fail_second_and_rollback)):
                with self.assertRaisesRegex(RuntimeError, "backup retained at"):
                    install_replay.install("default", Path("/unused"), models)
            backups = list(models.glob(".default-backup-*"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_bytes(), b"old-model")
            self.assertEqual((models / "default.s2fp").read_bytes(), b"new-model")
            self.assertEqual((models / "default.golden").read_bytes(), b"old-golden")

    def test_second_replace_failure_restores_both_old_files(self):
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory)
            (models / "default.s2fp").write_bytes(b"old-model")
            (models / "default.golden").write_bytes(b"old-golden")
            replace = os.replace
            calls = 0

            def fail_second(source, destination):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("injected second replacement failure")
                return replace(source, destination)

            with (mock.patch.object(install_replay, "verified_artifacts",
                                    return_value=(b"new-model", b"new-golden")),
                  mock.patch.object(install_replay.os, "replace", side_effect=fail_second)):
                with self.assertRaisesRegex(OSError, "injected second"):
                    install_replay.install("default", Path("/unused"), models)
            self.assertEqual((models / "default.s2fp").read_bytes(), b"old-model")
            self.assertEqual((models / "default.golden").read_bytes(), b"old-golden")
            self.assertEqual(sorted(path.name for path in models.iterdir()),
                             ["default.golden", "default.s2fp"])

    def test_forged_aggregate_pass_cannot_override_detailed_counts(self):
        summary = json.loads((RESULTS / "qualification.json").read_text())
        row = next(row for row in summary["models"] if row["name"] == "default")
        before = json.loads((RESULTS / "default-baseline.json").read_text())
        after = json.loads((RESULTS / "default-candidate.json").read_text())
        install_replay.verify_gate(row, before, after)
        forged = copy.deepcopy(row)
        forged["candidate_by_mode"]["context"] = 0
        forged["passed"] = True
        with self.assertRaisesRegex(ValueError, "aggregate does not match"):
            install_replay.verify_gate(forged, before, after)


if __name__ == "__main__":
    unittest.main()
