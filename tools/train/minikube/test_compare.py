"""Reject incomplete or altered replay artifacts before parity comparison."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import compare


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
            golden.write_bytes(b"golden")
            report = {"models": [{"name": "default", "selected_path": "selected/default.s2fp",
                                  "selected_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                                  "golden": {"path": "selected/default.golden",
                                             "sha256": hashlib.sha256(golden.read_bytes()).hexdigest()}}]}
            (run / "replay-report.json").write_text(json.dumps(report))
            with self.assertRaises(OSError):
                compare.latest_report(work)
            (run / "complete").write_text("complete\n")
            self.assertEqual(compare.latest_report(work), report)
            golden.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "golden digest mismatch"):
                compare.latest_report(work)


if __name__ == "__main__":
    unittest.main()
