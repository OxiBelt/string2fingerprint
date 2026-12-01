"""Mocked regression tests for the trusted-main history downloader."""

from __future__ import annotations

import datetime as dt
from email.message import Message
import hashlib
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import sys
import tempfile
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import Request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_history as history  # noqa: E402
import trend  # noqa: E402
from test_trend import report as full_report  # noqa: E402


NOW = dt.datetime(2026, 11, 30, 12, tzinfo=dt.timezone.utc)
ENV = {
    "GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "workflow_dispatch",
    "GITHUB_REF": "refs/heads/main", "GITHUB_REPOSITORY": history.REPOSITORY,
    "GITHUB_TOKEN": "test-token",
}
SOURCE_SHA = "a" * 40
DEFAULT_REPORT = {"schema_version": 2, "week": "2026-W47",
                  "source": {"commit": SOURCE_SHA}}


def zipped(report: bytes | None = None, *, report_name: str = "report.json",
           **entries: bytes) -> bytes:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(report_name, json.dumps(DEFAULT_REPORT).encode() if report is None else report)
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


class Response:
    def __init__(self, payload: bytes):
        self.payload = payload
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        return self.payload[:size]

    def close(self) -> None:
        self.closed = True


def run(run_id: int, updated: str, *, event: str = "schedule",
        branch: str = "main", head_sha: str = SOURCE_SHA) -> dict:
    return {"id": run_id, "head_branch": branch, "status": "completed",
            "event": event, "created_at": updated, "run_started_at": updated,
            "updated_at": updated, "head_sha": head_sha}


class RoutingOpener:
    def __init__(self, runs: list[dict], archive: bytes | None = None,
                 total_count: int | None = None):
        self.runs = runs
        self.archive = archive if archive is not None else zipped()
        self.total_count = len(runs) if total_count is None else total_count
        self.requests: list[Request] = []

    def open(self, request: Request, timeout: int = 30):
        self.requests.append(request)
        url = request.full_url
        if urlsplit(url).path == f"/repos/{history.REPOSITORY}/actions/workflows/robustness.yml/runs":
            page = parse_qs(urlsplit(url).query).get("page")
            payload = {"total_count": self.total_count,
                       "workflow_runs": self.runs if page == ["1"] else []}
        elif "/artifacts?" in url:
            payload = {"artifacts": [{"id": 1, "name": "robustness-full",
                                      "expired": False,
                                      "archive_download_url": f"{history.API_ROOT}/artifact/1/zip"}]}
        elif url.endswith("/artifact/1/zip"):
            return Response(self.archive)
        else:
            raise AssertionError(f"unexpected request URL: {url}")
        return Response(json.dumps(payload).encode())


class FetchHistoryTests(unittest.TestCase):
    def test_cross_origin_redirect_drops_authorization_and_cookies(self) -> None:
        handler = history.SafeRedirectHandler()
        request = Request("https://api.github.com/artifact/zip", headers={
            "Authorization": "Bearer secret", "Cookie": "session=secret",
        })
        redirected = handler.redirect_request(
            request, None, 302, "Found", Message(), "https://objects.example/archive.zip")
        self.assertIsNotNone(redirected)
        self.assertIsNone(redirected.get_header("Authorization"))
        self.assertIsNone(redirected.get_header("Cookie"))

    def test_same_origin_redirect_keeps_authorization(self) -> None:
        handler = history.SafeRedirectHandler()
        request = Request("https://api.github.com/artifact/zip",
                          headers={"Authorization": "Bearer secret"})
        redirected = handler.redirect_request(
            request, None, 302, "Found", Message(), "https://api.github.com/archive.zip")
        self.assertEqual(redirected.get_header("Authorization"), "Bearer secret")

    def test_invalid_zip_and_unsafe_paths_rejected(self) -> None:
        with self.assertRaisesRegex(history.FetchError, "valid ZIP"):
            history._report_from_zip(b"not a zip")
        unsafe = BytesIO()
        with zipfile.ZipFile(unsafe, "w") as archive:
            archive.writestr("report.json", b"{}")
            archive.writestr("../escape.txt", b"x")
        with self.assertRaisesRegex(history.FetchError, "unsafe"):
            history._report_from_zip(unsafe.getvalue())

    def test_only_named_aggregate_files_are_allowed(self) -> None:
        archive = zipped(**{
            "report.md": b"summary", "overlap.json": b"{}",
            "snapshot.json": b"{}", "comparison.json": b"{}",
            "comparison.md": b"comparison",
        })
        self.assertEqual(history._report_from_zip(archive)[1], DEFAULT_REPORT)
        nested = zipped(report_name="robustness-report/report.json", **{
            "robustness-report/report.md": b"summary",
            "robustness-report/overlap.json": b"{}",
            "robustness-gate/snapshot.json": b"{}",
            "robustness-gate/comparison.json": b"{}",
            "robustness-gate/comparison.md": b"comparison",
        })
        self.assertEqual(history._report_from_zip(nested)[1], DEFAULT_REPORT)
        for name in ("model.bin", "corpus.json", "nested/snapshot.json"):
            with self.subTest(name=name), self.assertRaisesRegex(history.FetchError, "unsafe"):
                history._report_from_zip(zipped(**{name: b"private"}))

    def test_artifact_cannot_supply_its_own_run_metadata(self) -> None:
        forged = {**DEFAULT_REPORT, "run": {"branch": "main"}}
        with self.assertRaisesRegex(history.FetchError, "run metadata"):
            history._report_from_zip(zipped(json.dumps(forged).encode()))

    def test_oversized_zip_and_report_rejected(self) -> None:
        opener = Mock()
        opener.open.return_value = Response(b"x" * (history.MAX_ZIP_BYTES + 1))
        # Exercise the bounded stream read used for artifact responses.
        with self.assertRaisesRegex(history.FetchError, "exceeds"):
            history._open(opener, Request("https://api.github.com/archive"), history.MAX_ZIP_BYTES)
        too_many = BytesIO()
        with zipfile.ZipFile(too_many, "w") as archive:
            for index in range(history.MAX_ZIP_FILES + 1):
                name = "report.json" if index == 0 else f"report-{index}.md"
                archive.writestr(name, b"{}")
        with self.assertRaisesRegex(history.FetchError, "number of files"):
            history._report_from_zip(too_many.getvalue())
        oversized = zipped(b" " * (history.MAX_REPORT_BYTES + 1))
        with self.assertRaisesRegex(history.FetchError, "2 MiB"):
            history._report_from_zip(oversized)

    def test_api_failure_is_reported_without_leaking_response(self) -> None:
        opener = Mock()
        opener.open.side_effect = HTTPError("https://api.github.com", 503, "Unavailable", {}, BytesIO(b"secret"))
        with self.assertRaisesRegex(history.FetchError, "HTTP 503") as raised:
            history._api_json(opener, "test-token", "/repos/test")
        self.assertNotIn("secret", str(raised.exception))

    def test_truncated_run_search_fails_instead_of_reporting_partial_history(self) -> None:
        counted = RoutingOpener([run(10, "2026-11-20T12:00:00Z")],
                                total_count=history.MAX_RUNS)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "history"
            with self.assertRaisesRegex(history.FetchError, "history selection limit"):
                history.fetch(output, env=ENV, now=NOW, opener=counted,
                              checkout=Path(directory) / "checkout")
            self.assertFalse(output.exists())
            self.assertFalse(any("/artifacts?" in req.full_url for req in counted.requests))

        incomplete = RoutingOpener([run(10, "2026-11-20T12:00:00Z")], total_count=2)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "history"
            with self.assertRaisesRegex(history.FetchError, "different count than reported"):
                history.fetch(output, env=ENV, now=NOW, opener=incomplete,
                              checkout=Path(directory) / "checkout")
            self.assertFalse(output.exists())

        for count in (None, "1", -1, True):
            payload = {"workflow_runs": [run(10, "2026-11-20T12:00:00Z")]}
            if count is not None:
                payload["total_count"] = count
            opener = Mock()
            opener.open.return_value = Response(json.dumps(payload).encode())
            with self.subTest(count=count), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "history"
                with self.assertRaisesRegex(history.FetchError, "valid workflow run count"):
                    history.fetch(output, env=ENV, now=NOW, opener=opener,
                                  checkout=Path(directory) / "checkout")
                self.assertFalse(output.exists())

        changing = Mock()

        def changed_count(request: Request, timeout: int = 30):
            page = int(parse_qs(urlsplit(request.full_url).query)["page"][0])
            payload = {"total_count": 2 if page == 1 else 3,
                       "workflow_runs": [run(page, "2026-11-20T12:00:00Z")]}
            return Response(json.dumps(payload).encode())

        changing.open.side_effect = changed_count
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "history"
            with self.assertRaisesRegex(history.FetchError, "count changed"):
                history.fetch(output, env=ENV, now=NOW, opener=changing,
                              checkout=Path(directory) / "checkout")
            self.assertFalse(output.exists())

        class SaturatedOpener:
            def __init__(self):
                self.requests: list[Request] = []

            def open(self, request: Request, timeout: int = 30):
                self.requests.append(request)
                page = int(parse_qs(urlsplit(request.full_url).query)["page"][0])
                rows = [run((page - 1) * 100 + index + 1, "2026-11-20T12:00:00Z")
                        for index in range(100)]
                return Response(json.dumps({"total_count": 999, "workflow_runs": rows}).encode())

        saturated = SaturatedOpener()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "history"
            with self.assertRaisesRegex(history.FetchError, "history selection limit"):
                history.fetch(output, env=ENV, now=NOW, opener=saturated,
                              checkout=Path(directory) / "checkout")
            self.assertFalse(output.exists())
            self.assertEqual(len(saturated.requests), history.MAX_RUN_PAGES)

    def test_only_recent_updated_main_schedule_or_dispatch_runs_are_used(self) -> None:
        eligible = run(10, "2026-11-20T12:00:00Z", event="workflow_dispatch")
        opener = RoutingOpener([
            run(11, "2026-11-22T12:00:00Z", event="push"),
            run(12, "2026-11-21T12:00:00Z", branch="other"),
            run(13, "2026-08-01T12:00:00Z"),
            eligible,
        ])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "history"
            count = history.fetch(output, env=ENV, now=NOW, opener=opener,
                                  checkout=Path(directory) / "checkout")
            reports = list(output.glob("*.json"))
            report_raw = reports[0].read_bytes()
            downloaded = json.loads(report_raw)
            sidecar = Path(str(reports[0]) + ".meta")
            metadata = json.loads(sidecar.read_text())
            self.assertEqual(trend._read_metadata(reports[0], report_raw), metadata)
        self.assertEqual(count, 1)
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0].name, "report-2026-W47-run-10.json")
        self.assertEqual(sidecar.name, "report-2026-W47-run-10.json.meta")
        self.assertEqual(downloaded, DEFAULT_REPORT)
        self.assertEqual(metadata, {
            "run_id": "10", "branch": "main", "status": "completed", "week": "2026-W47",
            "run_updated_at": "2026-11-20T12:00:00Z", "source_commit": SOURCE_SHA,
            "report_sha256": hashlib.sha256(report_raw).hexdigest(),
        })
        run_queries = [req.full_url for req in opener.requests if "/runs?" in req.full_url]
        self.assertTrue(run_queries)
        self.assertTrue(all("/actions/workflows/robustness.yml/runs?" in url for url in run_queries))
        self.assertTrue(all("branch=main" in url and "status=completed" in url for url in run_queries))
        self.assertEqual(sum("/artifacts?" in req.full_url for req in opener.requests), 1)

    def test_latest_update_wins_even_when_api_order_differs(self) -> None:
        opener = RoutingOpener([
            run(10, "2026-11-19T12:00:00Z"),
            run(11, "2026-11-20T12:00:00Z"),
        ])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "history"
            self.assertEqual(history.fetch(output, env=ENV, now=NOW, opener=opener,
                                           checkout=Path(directory) / "checkout"), 1)
            self.assertEqual([path.name for path in output.glob("*.json")],
                             ["report-2026-W47-run-11.json"])

    def test_missing_or_invalid_update_fails_before_artifact_requests(self) -> None:
        for value in (None, "invalid", "2026-11-20T12:00:00", 123):
            bad = run(10, "2026-11-20T12:00:00Z")
            if value is None:
                del bad["updated_at"]
            else:
                bad["updated_at"] = value
            opener = RoutingOpener([bad])
            with self.subTest(value=value), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "history"
                with self.assertRaisesRegex(history.FetchError, "invalid updated_at"):
                    history.fetch(output, env=ENV, now=NOW, opener=opener,
                                  checkout=Path(directory) / "checkout")
                self.assertFalse(output.exists())
                self.assertFalse(any("/artifacts?" in req.full_url for req in opener.requests))

    def test_no_eligible_history_succeeds_without_timestamp(self) -> None:
        ineligible = run(10, "2026-11-20T12:00:00Z", event="push")
        del ineligible["updated_at"]
        opener = RoutingOpener([ineligible])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "history"
            self.assertEqual(history.fetch(output, env=ENV, now=NOW, opener=opener,
                                           checkout=Path(directory) / "checkout"), 0)
            self.assertEqual(list(output.iterdir()), [])

    def test_iso_year_boundary_uses_utc_update_week(self) -> None:
        previous = {**DEFAULT_REPORT, "week": "2027-W01"}
        opener = RoutingOpener([run(10, "2027-01-03T23:30:00-02:00")],
                               archive=zipped(json.dumps(previous).encode()))
        now = dt.datetime(2027, 1, 11, 12, tzinfo=dt.timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "history"
            self.assertEqual(history.fetch(output, env=ENV, now=now, opener=opener,
                                           checkout=Path(directory) / "checkout"), 1)
            self.assertEqual([path.name for path in output.glob("*.json")],
                             ["report-2027-W01-run-10.json"])
            metadata = json.loads(next(output.glob("*.meta")).read_text())
            self.assertEqual(metadata["run_updated_at"], "2027-01-04T01:30:00Z")

    def test_ninety_day_boundary_uses_run_update_time(self) -> None:
        previous = {**DEFAULT_REPORT, "week": "2026-W36"}
        archive = zipped(json.dumps(previous).encode())
        for updated, expected in (("2026-09-01T12:00:00Z", 1),
                                  ("2026-09-01T11:59:59Z", 0)):
            opener = RoutingOpener([run(10, updated)], archive=archive)
            with self.subTest(updated=updated), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "history"
                self.assertEqual(history.fetch(output, env=ENV, now=NOW, opener=opener,
                                               checkout=Path(directory) / "checkout"), expected)
                self.assertEqual(len(list(output.glob("*.json"))), expected)

    def test_rerun_update_in_later_week_excludes_old_report(self) -> None:
        previous = {**DEFAULT_REPORT, "week": "2026-W49"}
        opener = RoutingOpener([run(10, "2026-12-07T12:00:00Z")],
                               archive=zipped(json.dumps(previous).encode()))
        now = dt.datetime(2026, 12, 14, 12, tzinfo=dt.timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "history"
            self.assertEqual(history.fetch(output, env=ENV, now=now, opener=opener,
                                           checkout=Path(directory) / "checkout"), 0)
            self.assertEqual(list(output.iterdir()), [])
            self.assertEqual(sum("/artifacts?" in req.full_url for req in opener.requests), 1)

    def test_api_shaped_history_reaches_trend(self) -> None:
        previous = full_report("2026-W47")
        opener = RoutingOpener([run(10, "2026-11-20T12:00:00Z")],
                               archive=zipped(json.dumps(previous).encode()))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            history_dir = root / "history"
            self.assertEqual(history.fetch(history_dir, env=ENV, now=NOW, opener=opener,
                                           checkout=root / "checkout"), 1)
            current_path = root / "current.json"
            current_raw = json.dumps(full_report("2026-W49")).encode()
            current_path.write_bytes(current_raw)
            Path(str(current_path) + ".meta").write_text(json.dumps({
                "run_id": "20", "branch": "main", "status": "completed",
                "completed_at": "2026-11-30T12:00:00Z", "source_commit": SOURCE_SHA,
                "report_sha256": hashlib.sha256(current_raw).hexdigest(),
            }))
            trend_dir = root / "trend"
            self.assertEqual(trend.main([str(current_path), str(history_dir), str(trend_dir)]), 0)
            result = json.loads((trend_dir / "trend.json").read_text())
            for cohort in ("fixed", "rotating"):
                rows = result["suite_versions"]["1"]["cohorts"][cohort]
                self.assertTrue(next(row for row in rows if row["week"] == "2026-W47")["present"])

    def test_report_source_must_match_run_head_sha(self) -> None:
        opener = RoutingOpener([run(10, "2026-11-20T12:00:00Z", head_sha="b" * 40)])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(history.FetchError, "source commit"):
                history.fetch(Path(directory) / "history", env=ENV, now=NOW,
                              opener=opener, checkout=Path(directory) / "checkout")
            self.assertEqual(list(Path(directory).glob("history/*.json")), [])

    def test_manual_override_week_is_omitted(self) -> None:
        overridden = {**DEFAULT_REPORT, "week": "2026-W46"}
        opener = RoutingOpener([run(10, "2026-11-20T12:00:00Z",
                                    event="workflow_dispatch")],
                               archive=zipped(json.dumps(overridden).encode()))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "history"
            count = history.fetch(output, env=ENV, now=NOW, opener=opener,
                                  checkout=Path(directory) / "checkout")
            self.assertEqual(count, 0)
            self.assertEqual(list(output.iterdir()), [])

    def test_missing_weeks_are_omitted_and_output_must_be_outside_checkout(self) -> None:
        opener = RoutingOpener([run(10, "2026-11-20T12:00:00Z")])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "checkout"
            root.mkdir()
            with self.assertRaisesRegex(history.FetchError, "outside the checkout"):
                history.fetch(root / "reports", env=ENV, now=NOW, opener=opener, checkout=root)
            output = Path(directory) / "history"
            count = history.fetch(output, env=ENV, now=NOW, opener=opener, checkout=root)
            self.assertEqual(count, 1)
            self.assertEqual(len(list(output.glob("*.json"))), 1)

    def test_environment_guards(self) -> None:
        for key, value in (("GITHUB_ACTIONS", "false"),
                           ("GITHUB_EVENT_NAME", "pull_request"),
                           ("GITHUB_REF", "refs/heads/feature"),
                           ("GITHUB_REPOSITORY", "someone/else")):
            bad = {**ENV, key: value}
            with self.subTest(key=key), self.assertRaises(history.FetchError):
                history._validate_environment(bad)


if __name__ == "__main__":
    unittest.main()
