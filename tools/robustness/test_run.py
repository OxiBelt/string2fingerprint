"""Tests of numeric probe parsing and aggregate report accounting."""

import json
import subprocess
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cases
import run
import compare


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

    def test_evaluation_digest_is_stable_and_has_expected_shape(self):
        digest = run.evaluation_digest()
        self.assertEqual(len(digest), 64)
        self.assertEqual(set(digest) - set("0123456789abcdef"), set())

    def test_snapshot_discards_source_and_rotating_cohort(self):
        report = compare_test_report()
        result = compare.extract_snapshot(report, "a" * 64)
        self.assertEqual(result["schema_version"], 2)
        self.assertEqual(result["suite_version"], run.SUITE_VERSION)
        self.assertEqual(result["seed"], run.FIXED_SEED)
        self.assertNotIn("source", result)
        self.assertNotIn("week", result)
        self.assertNotIn("rotating", str(result))
        self.assertNotIn("secret-input", str(result))

    def test_snapshot_rejects_invalid_contract_inputs(self):
        original = compare_test_report()
        for change, message in (
            (lambda r: r.update(schema_version=1), "schema"),
            (lambda r: r.update(suite_version=run.SUITE_VERSION + 1), "suite"),
            (lambda r: r.update(profile="full", week="2026-W48"), "budget"),
            (lambda r: r["models"][0]["cohorts"][0].update(seed=18), "seed"),
            (lambda r: r["models"][0]["cohorts"][0]["static"].pop(), "totals"),
            (lambda r: r["models"][0]["cohorts"][0]["attack_search"].pop(), "incomplete"),
        ):
            report = json_copy(original)
            change(report)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                compare.extract_snapshot(report, "a" * 64)


def json_copy(value):
    import json
    return json.loads(json.dumps(value))


def compare_test_report(profile="smoke", seed=run.FIXED_SEED):
    import hashlib
    challenge = cases.generate(profile, seed)
    scored = [{"scores": [0] * 8, "flags": 0, "field_flags": 0} for _ in challenge]
    static = run.static_rows(challenge, scored)
    attack = []
    for mode in compare.MODES:
        selected = [case for case in challenge
                    if ((case.family == "e5_fields" and case.view == "whole_query"
                         and case.labels.bit_count() == 1) if mode == "fields"
                        else (case.kind == "attack_anchor" and case.labels.bit_count() == 1 and case.labels >= 4))]
        totals = {}
        for item in selected:
            category = run.CATEGORIES[item.labels.bit_length() - 1]
            totals[category] = totals.get(category, 0) + 1
        attack.extend({"mode": mode, "category": category, "total": total,
                       "initially_flagged": 0, "evaded": 0, "fully_unflagged": 0,
                       "median_evaluations_for_evaded": None, "median_evaluations_for_unflagged": None}
                      for category, total in sorted(totals.items()))
    benign_total = sum(case.kind == "benign_anchor" for case in challenge)
    corpus_hash = hashlib.sha256(cases.encode_corpus(challenge)).hexdigest()
    cohort = {"name": "fixed", "seed": seed, "cases": len(challenge),
              "corpus_sha256": corpus_hash, "static": static,
              "encoded_pairs": run.encoded_pair_rows(challenge, scored),
              "field_pairs": run.field_pair_rows(challenge, scored),
              "attack_search": attack,
              "benign_search": {"total": benign_total, "initially_flagged": 0, "finally_flagged": 0,
                                "induced_flagged": 0, "induced_by_category": dict.fromkeys(run.CATEGORIES, 0),
                                "median_evaluations": 0, "maximum_evaluations": 0}}
    return {"schema_version": 2, "suite_version": run.SUITE_VERSION, "evaluation_sha256": "a" * 64,
            "profile": profile, "search_budget": 128 if profile == "smoke" else 2000,
            "source": {"commit": "c" * 40, "parents": [], "clean": True, "worktree_sha256": None},
            "week": None if profile == "smoke" else "2026-W48", "limits": [], "models": [{"name": "balanced", "model_sha256": "d" * 64,
                "thresholds": [128] * 8, "backend": "scalar", "cohorts": [cohort]}]}


if __name__ == "__main__":
    unittest.main()
