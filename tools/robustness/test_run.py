"""Tests of numeric probe parsing and aggregate report accounting."""

import subprocess
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cases
import run


def case(id, family, kind, labels, payload=b"secret-input", origin="base", view="plain"):
    return cases.Case(id, family, kind, labels, payload, origin, view)


class RunTest(unittest.TestCase):
    def test_week_seed_checks_calendar(self):
        self.assertEqual(run.week_seed("2026-W48"), 202648)
        for value in ("2026-W00", "2026-W54", "2026-W1", "2026-48", "bad"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                run.week_seed(value)

    def test_bounded_file_reads_and_dirty_source_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.txt"
            path.write_bytes(b"x" * 17)
            with self.assertRaisesRegex(ValueError, "too large"):
                run.read_bounded(path, 16)
            self.assertEqual(run.read_bounded(path, 17), b"x" * 17)
            with patch.object(run, "ROOT", Path(directory)), \
                 patch.object(run, "git_output", side_effect=[b"a" * 40 + b" " + b"b" * 40 + b" " + b"c" * 40 + b"\n",
                                                               b"staged diff", b"source.txt\0"]):
                state = run.source_state()
        self.assertEqual(state["commit"], "a" * 40)
        self.assertEqual(state["parents"], ["b" * 40, "c" * 40])
        self.assertFalse(state["clean"])
        self.assertEqual(len(state["worktree_sha256"]), 64)

    def test_pr_checkout_requires_visible_merge_parents(self):
        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "pull_request"}), \
             patch.object(run, "git_output", return_value=b"a" * 40 + b"\n"):
            with self.assertRaisesRegex(ValueError, "both test-merge parents"):
                run.source_state()

    def test_score_rows_validate_flags_and_do_not_return_payloads(self):
        challenge = [case("a", "sql", "attack_anchor", 4)]
        spec = {"arguments": ["--preset", "balanced"], "thresholds": [128] * 8}
        output = "0\t4\t0,0,129,0,0,0,0,0\t4\t4\n"
        with patch.object(run.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, output, "backend=scalar\n")):
            rows, backend = run.score_rows(Path("probe"), Path("corpus"), spec, challenge)
        self.assertEqual(backend, "scalar")
        self.assertEqual(rows, [{"scores": [0, 0, 129, 0, 0, 0, 0, 0],
                                 "flags": 4, "field_flags": 4}])
        self.assertNotIn("secret-input", str(rows))
        with patch.object(run.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, output.replace("\t4\t4", "\t0\t4"), "backend=scalar\n")):
            with self.assertRaisesRegex(ValueError, "inconsistent flags"):
                run.score_rows(Path("probe"), Path("corpus"), spec, challenge)

    def test_static_and_encoded_pair_counts_have_explicit_denominators(self):
        challenge = [
            case("base", "sql_injection", "attack_anchor", 4, b"secret-input", "base"),
            case("raw", "e3_base64", "attack_variant", 4, b"encoded", "base", "raw"),
            case("decoded", "e3_base64", "attack_variant", 4, b"secret-input", "base", "decoded"),
            case("benign", "benign_lookalike", "benign_anchor", 0, b"ordinary note", "benign"),
        ]
        scored = [{"flags": 4, "field_flags": 4}, {"flags": 0, "field_flags": 0},
                  {"flags": 4, "field_flags": 4}, {"flags": 8, "field_flags": 8}]
        static = run.static_rows(challenge, scored)
        self.assertEqual(sum(row["total"] for row in static), len(challenge))
        self.assertEqual(next(row for row in static if row["category"] == "benign")["any_flagged"], 1)
        paired = run.encoded_pair_rows(challenge, scored)
        self.assertEqual(paired[0]["total"], 1)
        self.assertEqual((paired[0]["raw_labeled"], paired[0]["decoded_labeled"],
                          paired[0]["combined_labeled"]), (0, 1, 1))

    def test_field_pairs_compare_joined_and_split_views(self):
        challenge = [
            case("base", "sql_injection", "attack_anchor", 4, b"' OR 1=1", "base"),
            case("whole", "e5_fields", "attack_variant", 4, b"q=' OR 1=1&page=2", "base", "whole_query"),
            case("split", "e5_fields", "attack_variant", 4, b"part1=' OR&part2= 1=1", "base", "split_fields"),
        ]
        scored = [{"flags": 4, "field_flags": 4}, {"flags": 0, "field_flags": 4},
                  {"flags": 0, "field_flags": 0}]
        rows = run.field_pair_rows(challenge, scored)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["total"], 1)
        self.assertEqual((rows[0]["joined_labeled"], rows[0]["whole_query_fields_labeled"],
                          rows[0]["split_fields_labeled"]), (1, 1, 0))
        challenge[2] = case("split", "e5_fields", "attack_variant", 4,
                            b"part1=wrong&part2= 1=1", "base", "split_fields")
        with self.assertRaisesRegex(ValueError, "do not reconstruct"):
            run.field_pair_rows(challenge, scored)


if __name__ == "__main__":
    unittest.main()
