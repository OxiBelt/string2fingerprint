"""Keep the recorded one-shot aggregate evidence tied to the frozen inputs."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import qualify

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RecordedQualificationTests(unittest.TestCase):
    def test_all_recorded_reports_reproduce_the_promotion_counts(self):
        summary = json.loads((RESULTS / "qualification.json").read_text())
        frozen = json.loads((HERE / "candidates.json").read_text())
        self.assertEqual(summary["candidate_manifest_sha256"], sha(HERE / "candidates.json"))
        self.assertEqual(summary["qualification_source_sha256"], sha(HERE / "cases.py"))
        self.assertEqual(summary["overlap_count"], 0)
        expected = {row["name"] for row in frozen["models"]
                    if row["qualification_status"] == "pending_holdout"}
        self.assertEqual({row["name"] for row in summary["models"]}, expected)
        for row in summary["models"]:
            name = row["name"]
            before_path = RESULTS / f"{name}-baseline.json"
            after_path = RESULTS / f"{name}-candidate.json"
            self.assertEqual(sha(before_path), row["baseline_report_sha256"])
            self.assertEqual(sha(after_path), row["candidate_report_sha256"])
            before = json.loads(before_path.read_text())
            after = json.loads(after_path.read_text())
            self.assertEqual(qualify.failure_counts(before), row["baseline_by_mode"])
            self.assertEqual(qualify.failure_counts(after), row["candidate_by_mode"])
            self.assertEqual(qualify.benign_counts(before), row["baseline_benign"])
            self.assertEqual(qualify.benign_counts(after), row["candidate_benign"])
            calculated = qualify.gate(row["baseline_by_mode"], row["candidate_by_mode"])
            self.assertEqual(calculated["passed"], row["passed"])
            self.assertTrue(row["passed"])

    def test_overlap_report_matches_the_authored_suite_and_replay_manifest(self):
        audit = json.loads((RESULTS / "overlap.json").read_text())
        frozen = json.loads((HERE / "candidates.json").read_text())
        self.assertEqual(audit["qualification_source_sha256"], sha(HERE / "cases.py"))
        self.assertEqual(audit["replay_inputs_sha256"], sha(HERE / "replay_inputs.json"))
        self.assertEqual(audit["replay_source_manifest_sha256"], frozen["source_manifest_sha256"])
        self.assertEqual(audit["overlap_count"], 0)


if __name__ == "__main__":
    unittest.main()
