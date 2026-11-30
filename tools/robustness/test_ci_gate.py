"""End-to-end baseline verification around the aggregate comparator."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ci_gate
import compare
import run
import test_run


class CiGateTest(unittest.TestCase):
    def test_checked_in_snapshot_must_match_measurement(self):
        report = test_run.compare_test_report()
        report["evaluation_sha256"] = run.evaluation_digest()
        expected = compare.extract_snapshot(report, run.evaluation_digest())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baselines = root / "baselines"
            baselines.mkdir()
            report_path = root / "report.json"
            report_path.write_text(json.dumps(report))
            baseline_path = baselines / "shipped-smoke.json"
            baseline_path.write_text(json.dumps(expected))
            with patch.object(ci_gate, "BASELINES", baselines):
                result = ci_gate.gate_shipped(report_path, root / "out", is_pr=False)
                self.assertTrue(result["passed"])
                stale = copy.deepcopy(expected)
                stale["models"][0]["model_sha256"] = "0" * 64
                baseline_path.write_text(json.dumps(stale))
                with self.assertRaisesRegex(ValueError, "does not match"):
                    ci_gate.gate_shipped(report_path, root / "out", is_pr=False)

    def test_pr_uses_parent_snapshot_and_requires_version_bump(self):
        report = test_run.compare_test_report()
        report["evaluation_sha256"] = run.evaluation_digest()
        expected = compare.extract_snapshot(report, run.evaluation_digest())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baselines = root / "baselines"
            baselines.mkdir()
            (baselines / "shipped-smoke.json").write_text(json.dumps(expected))
            report_path = root / "report.json"
            report_path.write_text(json.dumps(report))
            old = copy.deepcopy(expected)
            old["evaluation_sha256"] = "f" * 64
            with patch.object(ci_gate, "BASELINES", baselines), \
                 patch.object(ci_gate, "_parent_baseline", return_value=old):
                with self.assertRaisesRegex(ValueError, "without a suite-version bump"):
                    ci_gate.gate_shipped(report_path, root / "out", is_pr=True)


if __name__ == "__main__":
    unittest.main()
