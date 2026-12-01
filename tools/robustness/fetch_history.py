#!/usr/bin/env python3
"""Fetch bounded aggregate reports from trusted scheduled/manual main runs."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import zipfile
import zlib
from io import BytesIO


REPOSITORY = "OxiBelt/string2fingerprint"
API_ROOT = "https://api.github.com"
API_ORIGIN = ("https", "api.github.com", 443)
MAX_AGE = dt.timedelta(days=90)
MAX_WEEKS = 13
MAX_RUN_PAGES = 10
MAX_RUNS = 1000
MAX_API_BYTES = 2 * 1024 * 1024
MAX_ZIP_BYTES = 8 * 1024 * 1024
MAX_REPORT_BYTES = 2 * 1024 * 1024
MAX_ZIP_FILES = 20
USER_AGENT = "string2fingerprint-robustness-history"


class FetchError(ValueError):
    """A bounded, safe-to-print fetch or validation failure."""


def _origin(url: str) -> tuple[str, str, int | None]:
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    port = parsed.port or (443 if scheme == "https" else 80 if scheme == "http" else None)
    return scheme, (parsed.hostname or "").lower(), port


class SafeRedirectHandler(HTTPRedirectHandler):
    """Keep credentials on the GitHub API origin only."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and _origin(req.full_url) != _origin(newurl):
            for header in ("Authorization", "Proxy-Authorization", "Cookie"):
                redirected.remove_header(header)
        return redirected


def _validate_environment(env: dict[str, str]) -> str:
    if env.get("GITHUB_ACTIONS") != "true":
        raise FetchError("must run inside GitHub Actions")
    if env.get("GITHUB_EVENT_NAME") not in ("schedule", "workflow_dispatch"):
        raise FetchError("only schedule and workflow_dispatch runs are allowed")
    if env.get("GITHUB_REF") != "refs/heads/main":
        raise FetchError("GITHUB_REF must be refs/heads/main")
    if env.get("GITHUB_REPOSITORY") != REPOSITORY:
        raise FetchError("unexpected GITHUB_REPOSITORY")
    token = env.get("GITHUB_TOKEN", "")
    if not token or "\n" in token or "\r" in token:
        raise FetchError("GITHUB_TOKEN is missing or malformed")
    return token


def _read_response(response, limit: int) -> bytes:
    data = response.read(limit + 1)
    if len(data) > limit:
        raise FetchError(f"response exceeds {limit} bytes")
    return data


def _open(opener, request: Request, limit: int) -> bytes:
    try:
        response = opener.open(request, timeout=30)
        try:
            return _read_response(response, limit)
        finally:
            response.close()
    except HTTPError as exc:
        raise FetchError(f"GitHub request failed with HTTP {exc.code}") from None
    except (URLError, TimeoutError, OSError) as exc:
        # Do not include exception text: it can contain URLs or response data.
        raise FetchError(f"GitHub request failed ({type(exc).__name__})") from None


def _api_json(opener, token: str, path: str, query: dict[str, str] | None = None) -> dict[str, Any]:
    url = f"{API_ROOT}{path}"
    if query:
        url += "?" + urlencode(query)
    request = Request(url, headers={
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "User-Agent": USER_AGENT,
        "X-GitHub-Api-Version": "2022-11-28",
    })
    raw = _open(opener, request, MAX_API_BYTES)
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise FetchError("GitHub API returned malformed JSON") from None
    if not isinstance(payload, dict):
        raise FetchError("GitHub API returned an invalid JSON object")
    return payload


def _instant(value: Any) -> dt.datetime | None:
    if not isinstance(value, str):
        return None
    try:
        instant = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if instant.tzinfo is None:
        return None
    return instant.astimezone(dt.timezone.utc)


def _valid_name(info: zipfile.ZipInfo) -> bool:
    name = info.filename
    if (not name or "\x00" in name or "\\" in name or name.startswith("/")
            or re.match(r"^[A-Za-z]:", name)):
        return False
    parts = name.rstrip("/").split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    if name.endswith("/"):
        return False
    # upload-artifact may preserve the two source directories when paths from
    # both are included. Accept only their expected aggregate file names.
    report_names = {"report.json", "report.md", "overlap.json"}
    gate_names = {"snapshot.json", "comparison.json", "comparison.md"}
    if len(parts) == 1:
        return name in report_names | gate_names
    return len(parts) == 2 and (
        (parts[0] == "robustness-report" and parts[1] in report_names)
        or (parts[0] == "robustness-gate" and parts[1] in gate_names)
    )


def _report_from_zip(data: bytes) -> tuple[bytes, dict[str, Any]]:
    try:
        archive = zipfile.ZipFile(BytesIO(data))
    except (zipfile.BadZipFile, OSError):
        raise FetchError("artifact is not a valid ZIP archive") from None
    with archive:
        entries = archive.infolist()
        if not entries or len(entries) > MAX_ZIP_FILES:
            raise FetchError("artifact has an invalid number of files")
        names: set[str] = set()
        report_info = None
        for info in entries:
            basename = info.filename.rsplit("/", 1)[-1]
            if not _valid_name(info) or basename in names:
                raise FetchError("artifact contains an unsafe or duplicate ZIP path")
            names.add(basename)
            if info.flag_bits & 0x1:
                raise FetchError("encrypted ZIP entries are not accepted")
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise FetchError("symbolic links are not accepted in artifacts")
            if basename == "report.json":
                report_info = info
        if report_info is None:
            raise FetchError("artifact does not contain report.json")
        if report_info.file_size > MAX_REPORT_BYTES:
            raise FetchError("report.json exceeds 2 MiB")
        try:
            with archive.open(report_info) as stream:
                raw = stream.read(MAX_REPORT_BYTES + 1)
        except (zipfile.BadZipFile, RuntimeError, OSError, EOFError, zlib.error):
            raise FetchError("artifact report is malformed") from None
        if len(raw) > MAX_REPORT_BYTES or len(raw) != report_info.file_size:
            raise FetchError("report.json exceeds 2 MiB or is truncated")
        try:
            report = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise FetchError("report.json is malformed") from None
        if not isinstance(report, dict):
            raise FetchError("report.json must contain a JSON object")
        if "run" in report:
            raise FetchError("artifact report must not contain run metadata")
        return raw, report


def _runs(opener, token: str) -> list[dict[str, Any]]:
    all_runs: list[dict[str, Any]] = []
    reported_total: int | None = None
    for page in range(1, MAX_RUN_PAGES + 1):
        result = _api_json(opener, token,
                           f"/repos/{REPOSITORY}/actions/workflows/robustness.yml/runs", {
            "branch": "main", "status": "completed", "per_page": "100", "page": str(page),
        })
        count = result.get("total_count")
        if type(count) is not int or count < 0:
            raise FetchError("GitHub API response omitted a valid workflow run count")
        if reported_total is None:
            reported_total = count
            if reported_total >= MAX_RUNS:
                raise FetchError("GitHub workflow run search exceeds the history selection limit")
        elif count != reported_total:
            raise FetchError("GitHub workflow run count changed during pagination")
        runs = result.get("workflow_runs")
        if not isinstance(runs, list):
            raise FetchError("GitHub API response omitted workflow_runs")
        if not runs:
            break
        for run in runs:
            if not isinstance(run, dict):
                continue
            all_runs.append(run)
            if len(all_runs) >= MAX_RUNS:
                raise FetchError("GitHub workflow run search exceeds the history selection limit")
    if reported_total != len(all_runs):
        raise FetchError("GitHub workflow run search returned a different count than reported")
    return all_runs


def _artifacts(opener, token: str, run_id: int) -> list[dict[str, Any]]:
    result = _api_json(opener, token,
                       f"/repos/{REPOSITORY}/actions/runs/{run_id}/artifacts",
                       {"per_page": "100"})
    artifacts = result.get("artifacts")
    if not isinstance(artifacts, list):
        raise FetchError("GitHub API response omitted artifacts")
    return [item for item in artifacts if isinstance(item, dict)
            and item.get("name") == "robustness-full"
            and item.get("expired") is False
            and isinstance(item.get("archive_download_url"), str)
            and _origin(item["archive_download_url"]) == API_ORIGIN]


def _download_artifact(opener, token: str, url: str) -> bytes:
    if _origin(url) != API_ORIGIN:
        raise FetchError("artifact download URL is not a GitHub API URL")
    request = Request(url, headers={
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "User-Agent": USER_AGENT,
    })
    return _open(opener, request, MAX_ZIP_BYTES)


def _outside_checkout(output: Path, checkout: Path) -> Path:
    resolved = output.resolve()
    root = checkout.resolve()
    if resolved == root or root in resolved.parents:
        raise FetchError("output directory must be outside the checkout")
    return resolved


def fetch(output: Path, *, env: dict[str, str] | None = None,
          now: dt.datetime | None = None, opener=None,
          checkout: Path | None = None) -> int:
    env = os.environ if env is None else env
    token = _validate_environment(env)
    checkout = Path(__file__).resolve().parents[2] if checkout is None else checkout
    output = _outside_checkout(output, checkout)
    now = (dt.datetime.now(dt.timezone.utc) if now is None else now)
    if now.tzinfo is None:
        raise FetchError("current time must be timezone-aware")
    now = now.astimezone(dt.timezone.utc)
    current_week = now.date().isocalendar()[:2]
    current_monday = dt.date.fromisocalendar(*current_week, 1)
    first_week = current_monday - dt.timedelta(weeks=MAX_WEEKS)
    opener = build_opener(SafeRedirectHandler()) if opener is None else opener

    selected: dict[str, tuple[int, str, bytes, dict[str, Any]]] = {}
    eligible: list[tuple[dt.datetime, int, dict[str, Any]]] = []
    for run in _runs(opener, token):
        if run.get("head_branch") != "main" or run.get("status") != "completed":
            continue
        if run.get("event") not in ("schedule", "workflow_dispatch"):
            continue
        run_id = run.get("id")
        if type(run_id) is not int or run_id < 1:
            continue
        updated = _instant(run.get("updated_at"))
        if updated is None:
            raise FetchError("completed main workflow run has missing or invalid updated_at")
        eligible.append((updated, run_id, run))
    # GitHub's run listing need not be ordered by updated_at after a rerun.
    # Inspect the latest eligible update first until each week has an artifact.
    eligible.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for updated, run_id, run in eligible:
        if not now - MAX_AGE <= updated <= now:
            continue
        iso = updated.date().isocalendar()
        if (iso.year, iso.week) >= current_week or updated.date() < first_week:
            continue
        week = f"{iso.year:04d}-W{iso.week:02d}"
        if week in selected:
            continue
        candidates = _artifacts(opener, token, run_id)
        if not candidates:
            continue
        candidates.sort(key=lambda item: item.get("id", 0) if type(item.get("id")) is int else 0,
                        reverse=True)
        data = _download_artifact(opener, token, candidates[0]["archive_download_url"])
        report_raw, report = _report_from_zip(data)
        source = report.get("source")
        head_sha = run.get("head_sha")
        if (not isinstance(head_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", head_sha)
                or not isinstance(source, dict) or source.get("commit") != head_sha):
            raise FetchError("artifact report source commit does not match its workflow run")
        # A manual run can reproduce a different week. Its counts belong to
        # that requested week, so omit it from the completion-week history.
        if report.get("week") != week:
            continue
        metadata = {
            "run_id": str(run_id), "branch": "main", "status": "completed", "week": week,
            "run_updated_at": updated.isoformat().replace("+00:00", "Z"),
            "source_commit": head_sha,
            "report_sha256": hashlib.sha256(report_raw).hexdigest(),
        }
        selected[week] = (run_id, week, report_raw, metadata)
        if len(selected) == MAX_WEEKS:
            break

    output.mkdir(parents=True, exist_ok=True)
    for run_id, week, report_raw, metadata in selected.values():
        destination = output / f"report-{week}-run-{run_id}.json"
        sidecar = Path(str(destination) + ".meta")
        # Avoid following a pre-existing symlink in the caller's output path.
        if destination.is_symlink() or sidecar.is_symlink():
            raise FetchError("refusing to overwrite a symlink in output directory")
        destination.write_bytes(report_raw)
        sidecar.write_text(json.dumps(metadata, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Downloaded {len(selected)} prior weekly robustness report(s) to {output}")
    return len(selected)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path,
                        help="report directory outside the checkout")
    args = parser.parse_args(argv)
    try:
        fetch(args.out)
    except FetchError as exc:
        print(f"fetch_history: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
