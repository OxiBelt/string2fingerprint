"""Tests for the adaptive probe's numeric protocol and counts."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import adaptive
import cases


class AdaptiveTest(unittest.TestCase):
    def test_evade_rows_validate_numeric_results_and_budget(self):
        anchor = cases.Case("a", "sql_injection", "attack_anchor", 4,
                            b"' OR 1=1", "a", "whole")
        spec = {"arguments": ["--preset", "balanced"]}
        output = "0\t4\t4\t0\t0\t3\t4\t2\t-1\n"
        with patch.object(adaptive.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, output, "backend=scalar\n")):
            rows, backend = adaptive.evade_rows(Path("probe"), Path("corpus"), spec,
                                                [anchor], 8, 17, "spelling")
        self.assertEqual(backend, "scalar")
        self.assertEqual(rows[0]["initial"], 4)
        self.assertEqual(rows[0]["target"], 0)
        self.assertNotIn("' OR", str(rows))
        with patch.object(adaptive.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, output.replace("\t3\t4", "\t9\t4"), "backend=scalar\n")):
            with self.assertRaisesRegex(ValueError, "invalid results"):
                adaptive.evade_rows(Path("probe"), Path("corpus"), spec, [anchor], 8, 17, "spelling")

    def test_benign_search_report_aggregates_without_cases(self):
        anchor = cases.Case("b", "benign_lookalike", "benign_anchor", 0,
                            b"The printed example is ordinary prose.", "b", "whole")
        scored = [{"scores": [0] * 8, "flags": 0}]
        spec = {"thresholds": [128] + [256] * 7, "arguments": ["--preset", "balanced"]}

        def fake_score_rows(_probe, _corpus, _spec, expected):
            return ([{"scores": [min(len(case.payload), 255)] + [0] * 7,
                      "flags": int(len(case.payload) >= 128)} for case in expected], "scalar")

        with tempfile.TemporaryDirectory() as directory:
            row = adaptive.benign_search_row([anchor], scored, Path("probe"), Path(directory),
                                             spec, 17, 128, "scalar", fake_score_rows)
        self.assertEqual(row["total"], 1)
        self.assertLessEqual(row["maximum_evaluations"], 128)
        self.assertNotIn(anchor.payload.decode(), str(row))

    def test_attack_search_medians_use_only_successful_initially_flagged_cases(self):
        challenge = [
            cases.Case("hit", "sql_injection", "attack_anchor", 4, b"' OR 1=1", "hit", "whole"),
            cases.Case("miss", "sql_injection", "attack_anchor", 4, b"' OR 2=2", "miss", "whole"),
        ]
        scored = [{"flags": 4, "field_flags": 4}, {"flags": 0, "field_flags": 0}]
        spec = {"arguments": ["--preset", "balanced"]}

        def fake_evade(_probe, _corpus, _spec, expected, _budget, _seed, _mode):
            if not expected:
                return [], "scalar"
            return ([{"initial": 4, "target": 0, "all_final": 0,
                      "target_evaluations": 3, "all_evaluations": 5},
                     {"initial": 0, "target": 0, "all_final": 0,
                      "target_evaluations": 0, "all_evaluations": 0}], "scalar")

        with tempfile.TemporaryDirectory() as directory, patch.object(adaptive, "evade_rows", side_effect=fake_evade):
            rows = adaptive.attack_search_rows(challenge, scored, Path("probe"), Path(directory),
                                               spec, 17, 8, "scalar")
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual((row["total"], row["initially_flagged"], row["evaded"],
                              row["fully_unflagged"]), (2, 1, 1, 1))
            self.assertEqual(row["median_evaluations_for_evaded"], 3)
            self.assertEqual(row["median_evaluations_for_unflagged"], 5)


if __name__ == "__main__":
    unittest.main()
