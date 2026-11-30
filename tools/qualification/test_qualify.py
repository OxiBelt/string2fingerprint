"""Qualification gates count initial misses and guard every search mode."""

from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

import qualify


class QualificationGateTests(unittest.TestCase):
    def test_measurement_must_name_the_frozen_model_and_threshold(self):
        report = {"suite": "replay_qualification_v1", "schema_version": 2,
                  "models": [{"model_sha256": "a" * 64, "thresholds": [128] * 8}]}
        qualify.validate_measurement(report, "a" * 64, 128)
        with self.assertRaisesRegex(ValueError, "model or thresholds differ"):
            qualify.validate_measurement(report, "b" * 64, 128)
        with self.assertRaisesRegex(ValueError, "model or thresholds differ"):
            qualify.validate_measurement(report, "a" * 64, 192)

    def test_consumed_replay_work_refuses_a_second_holdout_run(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "qualification-consumed-v1.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "already consumed"):
                qualify.qualify({}, work, work / "probe", work / "new-output")

    def test_effective_escapes_include_initial_misses(self):
        rows = [{"mode": mode, "category": category, "total": 32,
                 "initially_flagged": 32, "fully_unflagged": 0}
                for mode in qualify.MODES for category in qualify.INJECTION_CATEGORIES]
        for mode, initial, escaped in (("spelling", 30, 3), ("words", 29, 4), ("context", 28, 5)):
            row = next(row for row in rows if row["mode"] == mode and row["category"] == "sql_injection")
            row["initially_flagged"] = initial
            row["fully_unflagged"] = escaped
        report = {"suite": "replay_qualification_v1", "schema_version": 2,
                  "models": [{"cohorts": [{"name": "fixed", "seed": 271,
                    "attack_search": rows}]}]}
        self.assertEqual(qualify.failure_counts(report),
                         {"spelling": 5, "words": 7, "context": 9})
        report["models"][0]["cohorts"][0]["attack_search"] = rows[:-1]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            qualify.failure_counts(report)

    def test_ten_percent_gain_and_each_mode_nonregression(self):
        base = {"spelling": 10, "words": 20, "context": 30}
        self.assertTrue(qualify.gate(base, {"spelling": 9, "words": 18, "context": 27})["passed"])
        self.assertFalse(qualify.gate(base, {"spelling": 10, "words": 18, "context": 27})["passed"])
        self.assertFalse(qualify.gate(base, {"spelling": 11, "words": 10, "context": 20})["passed"])


if __name__ == "__main__":
    unittest.main()
