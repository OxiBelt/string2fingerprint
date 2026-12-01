"""Regression tests for strict snapshot compatibility and gate boundaries."""

import copy
import unittest

import compare
import run
import test_run


def snapshot():
    return compare.extract_snapshot(test_run.compare_test_report(), "a" * 64)


def attack_row(data, category, mode="spelling"):
    return next(row for row in data["models"][0]["metrics"]["attack_search"]
                if row["category"] == category and row["mode"] == mode)


def benign(data, value):
    row = data["models"][0]["metrics"]["benign_search"]
    row["finally_flagged"] = value
    row["induced_flagged"] = value - row["initially_flagged"]
    row["total"] = max(row["total"], value)


class CompareTest(unittest.TestCase):
    def test_e3_combined_view_regression_is_gated_without_raw_only_rule(self):
        base = snapshot()
        benign(base, 2)
        pair = base["models"][0]["metrics"]["encoded_pairs"][0]
        pair["combined_labeled"] = pair["total"]
        pair["combined_any"] = pair["total"]
        current = copy.deepcopy(base)
        current_pair = current["models"][0]["metrics"]["encoded_pairs"][0]
        current_pair["combined_labeled"] = 0
        current_pair["combined_any"] = 0
        result = compare.compare(base, current)
        self.assertFalse(result["passed"])
        self.assertTrue(any("attack-side worsening" in failure for failure in result["models"][0]["failures"]))
        benign(current, 1)
        self.assertTrue(compare.compare(base, current)["passed"])

    def test_e5_field_pair_and_static_field_regressions_are_gated(self):
        base = snapshot()
        benign(base, 2)
        pair = base["models"][0]["metrics"]["field_pairs"][0]
        pair["split_fields_labeled"] = pair["total"]
        pair["split_fields_any"] = pair["total"]
        current = copy.deepcopy(base)
        current_pair = current["models"][0]["metrics"]["field_pairs"][0]
        current_pair["split_fields_labeled"] = 0
        current_pair["split_fields_any"] = 0
        self.assertFalse(compare.compare(base, current)["passed"])

        base = snapshot()
        benign(base, 2)
        row = next(row for row in base["models"][0]["metrics"]["static"]
                   if row["category"] == "sql_injection" and row["view"] != "raw")
        row["fields_any_flagged"] = row["total"]
        current = copy.deepcopy(base)
        current_row = next(row for row in current["models"][0]["metrics"]["static"]
                           if row["category"] == "sql_injection" and row["view"] != "raw")
        current_row["fields_any_flagged"] = 0
        self.assertFalse(compare.compare(base, current)["passed"])

    def test_smoke_caps_and_compensation_boundary(self):
        base = snapshot()
        benign(base, 5)
        attack_row(base, "sql_injection")["initially_flagged"] = 1
        attack_row(base, "markup_injection")["initially_flagged"] = 1
        attack_row(base, "path_traversal")["initially_flagged"] = 1
        current = copy.deepcopy(base)
        attack_row(current, "sql_injection")["initially_flagged"] = 0
        attack_row(current, "markup_injection")["initially_flagged"] = 0
        benign(current, 4)
        self.assertTrue(compare.compare(base, current)["passed"])

        current = copy.deepcopy(base)
        attack_row(current, "sql_injection")["initially_flagged"] = 1
        attack_row(current, "sql_injection")["initially_flagged"] = 0
        attack_row(current, "markup_injection")["initially_flagged"] = 1
        attack_row(current, "markup_injection")["initially_flagged"] = 0
        attack_row(current, "path_traversal")["initially_flagged"] = 1
        attack_row(current, "path_traversal")["initially_flagged"] = 0
        benign(current, 4)
        result = compare.compare(base, current)
        self.assertFalse(result["passed"])
        self.assertTrue(any("aggregate E" in failure for failure in result["models"][0]["failures"]))

    def test_any_attack_worsening_needs_b_decline(self):
        base = snapshot()
        benign(base, 2)
        attack_row(base, "sql_injection")["initially_flagged"] = 1
        current = copy.deepcopy(base)
        attack_row(current, "sql_injection")["initially_flagged"] = 0
        benign(current, 2)
        result = compare.compare(base, current)
        self.assertFalse(result["passed"])
        self.assertTrue(any("attack-side worsening" in failure for failure in result["models"][0]["failures"]))

    def test_benign_worsening_uses_ceil_ten_percent_attack_improvement(self):
        base = snapshot()
        attacks = base["models"][0]["metrics"]["attack_search"]
        for row in attacks[:15]:
            row["initially_flagged"] = 0
        current = copy.deepcopy(base)
        for row in current["models"][0]["metrics"]["attack_search"][:15]:
            row["initially_flagged"] = 1
        benign(current, 1)
        self.assertTrue(compare.compare(base, current)["passed"])

        current = copy.deepcopy(base)
        for row in current["models"][0]["metrics"]["attack_search"][:14]:
            row["initially_flagged"] = 1
        benign(current, 1)
        result = compare.compare(base, current)
        self.assertFalse(result["passed"])
        self.assertTrue(any("benign-side worsening" in failure for failure in result["models"][0]["failures"]))

    def test_static_benign_any_cap(self):
        base = snapshot()
        benign_row = next(row for row in base["models"][0]["metrics"]["static"] if row["category"] == "benign")
        benign_row["any_flagged"] = 0
        current = copy.deepcopy(base)
        benign_row_current = next(row for row in current["models"][0]["metrics"]["static"]
                                  if row["category"] == "benign")
        benign_row_current["any_flagged"] = 2
        result = compare.compare(base, current)
        self.assertFalse(result["passed"])
        self.assertTrue(any("static benign" in failure for failure in result["models"][0]["failures"]))

    def test_static_losses_and_benign_counts_are_gated(self):
        base = snapshot()
        base_rows = [row for row in base["models"][0]["metrics"]["static"]
                     if row["category"] == "sql_injection" and row["family"] == "e5_fields"]
        for base_row in base_rows:
            base_row["labeled_flagged"] = base_row["total"]
        current = copy.deepcopy(base)
        rows = [row for row in current["models"][0]["metrics"]["static"]
                if row["category"] == "sql_injection" and row["family"] == "e5_fields"]
        for row in rows:
            row["labeled_flagged"] = 0
        result = compare.compare(base, current)
        self.assertFalse(result["passed"])
        self.assertTrue(any("static sql_injection" in failure for failure in result["models"][0]["failures"]))

    def test_rejects_schema_profile_seed_corpus_and_missing_data(self):
        base = snapshot()
        for key, value in (("suite_version", run.SUITE_VERSION + 1), ("profile", "full"), ("seed", 99),
                           ("corpus_sha256", "f" * 64), ("search_budget", 2000)):
            current = copy.deepcopy(base)
            current[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare.compare(base, current)
        malformed = copy.deepcopy(base)
        malformed["models"][0]["metrics"]["attack_search"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            compare.compare(base, malformed)

    def test_prior_suite_snapshot_is_valid_but_not_directly_comparable(self):
        current = snapshot()
        prior = copy.deepcopy(current)
        prior["suite_version"] = 1
        self.assertEqual(compare._validate_snapshot(prior)["suite_version"], 1)
        with self.assertRaisesRegex(ValueError, "suite_version mismatch"):
            compare.compare(prior, current)

    def test_model_mapping_and_same_name_selection(self):
        base = snapshot()
        current = copy.deepcopy(base)
        current["models"][0]["name"] = "candidate"
        with self.assertRaisesRegex(ValueError, "model-name sets differ"):
            compare.compare(base, current)
        result = compare.compare(base, current, "balanced", "candidate")
        self.assertTrue(result["passed"])

    def test_snapshot_from_full_report_uses_only_fixed_cohort(self):
        report = test_run.compare_test_report("full")
        report["evaluation_sha256"] = run.evaluation_digest()
        rotating_report = test_run.compare_test_report("full", 202648)
        rotating = copy.deepcopy(rotating_report["models"][0]["cohorts"][0])
        rotating.update(name="rotating")
        report["models"][0]["cohorts"].append(rotating)
        result = compare.extract_snapshot(report, run.evaluation_digest())
        self.assertEqual(result["profile"], "full")
        self.assertEqual(result["search_budget"], 2000)
        self.assertEqual(result["corpus_sha256"], compare._expected_cohort("full", run.FIXED_SEED)["corpus_sha256"])

    def test_snapshot_and_gate_cli_write_readable_artifacts(self):
        import json
        import tempfile
        from pathlib import Path

        report = test_run.compare_test_report()
        report["evaluation_sha256"] = run.evaluation_digest()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_path = root / "report.json"
            snapshot_path = root / "snapshot.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(compare.main(["snapshot", "--report", str(report_path), "--out", str(snapshot_path)]), 0)
            saved = json.loads(snapshot_path.read_text(encoding="utf-8"))
            self.assertEqual(saved, compare.extract_snapshot(report, run.evaluation_digest()))
            out = root / "gate"
            self.assertEqual(compare.main(["gate", "--base", str(snapshot_path), "--current", str(snapshot_path),
                                           "--out", str(out)]), 0)
            result = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
            self.assertTrue(result["passed"])
            self.assertIn("comparison.md", {path.name for path in out.iterdir()})


if __name__ == "__main__":
    unittest.main()
