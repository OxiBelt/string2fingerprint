"""Checks for trusted-main aggregate trend selection and accounting."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import trend


def report(week: str, *, version: int = 1, schema: int = 2, digest: str = "c" * 64) -> dict:
    """Mirror run.py's top-level and per-model report shape."""
    year, number = map(int, week.split("-W"))
    cohorts = []
    for name, seed in (("fixed", 17), ("rotating", year * 100 + number)):
        cohorts.append({"name": name, "seed": seed, "cases": 11, "corpus_sha256": "b" * 64,
                        "static": [{"family": "e1", "category": "sql_injection", "view": "whole",
                                    "kind": "attack_anchor", "total": 11, "labeled_flagged": 7,
                                    "any_flagged": 8, "fields_any_flagged": 6}],
                        "encoded_pairs": [], "field_pairs": [],
                        "attack_search": [
                            {"mode": "spelling", "category": "sql_injection", "total": 6,
                             "initially_flagged": 4, "evaded": 2, "fully_unflagged": 1},
                            {"mode": "fields", "category": "sql_injection", "total": 4,
                             "initially_flagged": 3, "evaded": 1, "fully_unflagged": 0}],
                        "benign_search": {"total": 5, "initially_flagged": 1,
                                          "finally_flagged": 2, "induced_flagged": 1}})
    return {"schema_version": schema, "suite_version": version, "evaluation_sha256": digest,
            "profile": "full", "week": week, "search_budget": 2000,
            "source": {"commit": "a" * 40, "parents": [], "clean": True, "worktree_sha256": None},
            "models": [{"name": "balanced", "model_sha256": "d" * 64,
                        "thresholds": [128] * 8, "backend": "scalar", "cohorts": cohorts}]}


def metadata(week: str, run_id: str, day: str, *, branch: str = "main") -> dict:
    return {"run_id": run_id, "source_commit": "a" * 40, "branch": branch,
            "status": "completed", "conclusion": "success", "completed_at": f"{day}T12:00:00Z"}


class TrendTests(unittest.TestCase):
    def test_missing_weeks_and_e_b_denominators(self) -> None:
        result = trend.build(report("2026-W48"), [report("2026-W47")],
                             metadata("2026-W48", "20", "2026-11-27"),
                             [metadata("2026-W47", "10", "2026-11-20")])
        fixed = result["suite_versions"]["1"]["cohorts"]["fixed"]
        rotating = result["suite_versions"]["1"]["cohorts"]["rotating"]
        self.assertEqual(len(fixed), 13)
        self.assertEqual(fixed[-2]["models"][0]["E"], {"count": 4, "denominator": 10})
        self.assertEqual(fixed[-2]["models"][0]["B"], {"count": 2, "denominator": 5})
        self.assertEqual(rotating[-2]["models"][0]["seed"], 202647)
        self.assertFalse(fixed[0]["present"])
        self.assertIn("4/10", trend.render(result))
        self.assertIn("missing", trend.render(result))

    def test_latest_completed_main_run_per_week(self) -> None:
        old = report("2026-W47")
        new = report("2026-W47")
        new["models"][0]["cohorts"][0]["benign_search"]["finally_flagged"] = 3
        result = trend.build(report("2026-W48"), [old, new],
                             metadata("2026-W48", "20", "2026-11-27"),
                             [metadata("2026-W47", "10", "2026-11-19"),
                              metadata("2026-W47", "11", "2026-11-20")])
        self.assertEqual(result["suite_versions"]["1"]["cohorts"]["fixed"][-2]["models"][0]["B"]["count"], 3)

    def test_schema_and_evaluation_changes_partition(self) -> None:
        result = trend.build(report("2026-W48"), [
            report("2026-W47", schema=1), report("2026-W46", version=2),
            report("2026-W45", digest="e" * 64)],
            metadata("2026-W48", "20", "2026-11-27"),
            [None, metadata("2026-W46", "12", "2026-11-13"),
             metadata("2026-W45", "13", "2026-11-06")])
        self.assertEqual(result["skipped_schema1"], 1)
        self.assertEqual(set(result["suite_versions"]), {"1@" + "c" * 64, "1@" + "e" * 64, "2"})

    def test_invalid_selection_and_counts(self) -> None:
        current = report("2026-W48")
        meta = metadata("2026-W48", "20", "2026-11-27")
        with self.assertRaisesRegex(ValueError, "duplicate historical"):
            trend.build(current, [report("2026-W47")], meta,
                        [metadata("2026-W47", "20", "2026-11-20")])
        invalid = report("2026-W48")
        invalid["models"][0]["cohorts"][0]["attack_search"][0]["fully_unflagged"] = 7
        with self.assertRaisesRegex(ValueError, "attack count exceeds total"):
            trend.validate(invalid)
        with self.assertRaisesRegex(ValueError, "completed main"):
            trend.build(current, [], {**meta, "branch": "feature"}, [])

    def test_injected_history_and_current_sidecar_work_through_cli(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            history = base / "history"
            history.mkdir()
            current_path = base / "current.json"
            current_bytes = json.dumps(report("2026-W48")).encode()
            current_path.write_bytes(current_bytes)
            current_meta = metadata("2026-W48", "20", "2026-11-27")
            current_meta.update({"report_sha256": hashlib.sha256(current_bytes).hexdigest(),
                                 "source_commit": "a" * 40})
            Path(str(current_path) + ".meta").write_text(json.dumps(current_meta))
            previous = report("2026-W47")
            previous["run"] = {"id": "10", "branch": "main", "status": "completed",
                               "week": "2026-W47", "completed_at": "2026-11-20T12:00:00Z"}
            (history / "report-previous.json").write_text(json.dumps(previous))
            output = base / "output"
            self.assertEqual(trend.main([str(current_path), str(history), str(output)]), 0)
            self.assertEqual({p.name for p in output.iterdir()}, {"trend.json", "trend.md"})
            result = json.loads((output / "trend.json").read_text())
            self.assertTrue(result["suite_versions"]["1"]["cohorts"]["fixed"][-2]["present"])

    def test_current_report_accepts_injected_trusted_run_metadata(self) -> None:
        current = report("2026-W48")
        current["run"] = {"id": 20, "branch": "main", "status": "completed",
                          "week": "2026-W48", "completed_at": "2026-11-27T12:00:00Z"}
        self.assertTrue(trend.build(current, [])["suite_versions"]["1"]["cohorts"]["fixed"][-1]["present"])

    def test_historical_sidecar_accepts_run_updated_at(self) -> None:
        current = metadata("2026-W48", "20", "2026-11-27")
        historical = metadata("2026-W47", "10", "2026-11-20")
        historical.pop("completed_at")
        historical["run_updated_at"] = "2026-11-20T13:00:00+01:00"
        result = trend.build(report("2026-W48"), [report("2026-W47")], current, [historical])
        self.assertTrue(result["suite_versions"]["1"]["cohorts"]["fixed"][-2]["present"])

    def test_metadata_requires_exactly_one_timestamp_field(self) -> None:
        current = report("2026-W48")
        meta = metadata("2026-W48", "20", "2026-11-27")
        for invalid in (
            {key: value for key, value in meta.items() if key != "completed_at"},
            {**meta, "run_updated_at": "2026-11-27T12:00:00Z"},
        ):
            with self.subTest(fields=sorted(invalid)):
                with self.assertRaisesRegex(ValueError, "exactly one run timestamp"):
                    trend.build(current, [], invalid, [])

    def test_run_timestamp_must_be_aware_and_match_report_week(self) -> None:
        current = report("2026-W48")
        meta = metadata("2026-W48", "20", "2026-11-27")
        with self.assertRaisesRegex(ValueError, "invalid run timestamp"):
            trend.build(current, [], {**meta, "completed_at": "2026-11-27T12:00:00"}, [])
        with self.assertRaisesRegex(ValueError, "report week disagrees"):
            trend.build(current, [], {**meta, "completed_at": "2026-11-30T00:30:00Z"}, [])

    def test_malformed_oversized_and_sidecar_binding(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            path = base / "current.json"
            path.write_text("{")
            with self.assertRaisesRegex(ValueError, "malformed"):
                trend._read(path)
            path.write_bytes(b" " * (trend.MAX_REPORT_BYTES + 1))
            with self.assertRaisesRegex(ValueError, "exceeds"):
                trend._read(path)
            raw = json.dumps(report("2026-W48")).encode()
            path.write_bytes(raw)
            sidecar = metadata("2026-W48", "20", "2026-11-27")
            sidecar["report_sha256"] = hashlib.sha256(raw).hexdigest()
            Path(str(path) + ".meta").write_text(json.dumps(sidecar))
            self.assertEqual(trend._read_metadata(path), sidecar)
            path.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "digest disagrees"):
                trend._read_metadata(path)

    def test_output_contains_aggregates_without_payloads(self) -> None:
        current = report("2026-W48")
        current["models"][0]["cohorts"][0]["payload"] = "secret-input"
        result = trend.build(current, [], metadata("2026-W48", "20", "2026-11-27"), [])
        output = json.dumps(result) + trend.render(result)
        self.assertNotIn("secret-input", output)
        self.assertNotIn('"payload"', output)


if __name__ == "__main__":
    unittest.main()
