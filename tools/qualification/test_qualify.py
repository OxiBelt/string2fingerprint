"""Qualification gates count initial misses and guard every search mode."""

from __future__ import annotations

import unittest

import qualify


class QualificationGateTests(unittest.TestCase):
    def test_effective_escapes_include_initial_misses(self):
        report = {"suite": "replay_qualification_v1", "schema_version": 2,
                  "models": [{"cohorts": [{"name": "fixed", "seed": 271,
                    "attack_search": [
                        {"mode": "spelling", "total": 10, "initially_flagged": 8, "fully_unflagged": 3},
                        {"mode": "words", "total": 10, "initially_flagged": 7, "fully_unflagged": 4},
                        {"mode": "context", "total": 10, "initially_flagged": 6, "fully_unflagged": 5},
                    ]}]}]}
        self.assertEqual(qualify.failure_counts(report),
                         {"spelling": 5, "words": 7, "context": 9})

    def test_ten_percent_gain_and_each_mode_nonregression(self):
        base = {"spelling": 10, "words": 20, "context": 30}
        self.assertTrue(qualify.gate(base, {"spelling": 9, "words": 18, "context": 27})["passed"])
        self.assertFalse(qualify.gate(base, {"spelling": 10, "words": 18, "context": 27})["passed"])
        self.assertFalse(qualify.gate(base, {"spelling": 11, "words": 10, "context": 20})["passed"])


if __name__ == "__main__":
    unittest.main()
