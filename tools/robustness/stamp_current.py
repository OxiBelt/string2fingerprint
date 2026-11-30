#!/usr/bin/env python3
"""Bind a trusted-main full report to its workflow run for trend display."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import trend


REPOSITORY = "OxiBelt/string2fingerprint"


def stamp(report_path: Path, *, env: dict[str, str], now: dt.datetime) -> bool:
    if (env.get("GITHUB_ACTIONS") != "true" or env.get("GITHUB_REPOSITORY") != REPOSITORY
            or env.get("GITHUB_REF") != "refs/heads/main"
            or env.get("GITHUB_EVENT_NAME") not in ("schedule", "workflow_dispatch")):
        raise ValueError("trend metadata requires a trusted main workflow run")
    run_id = env.get("GITHUB_RUN_ID", "")
    source_commit = env.get("GITHUB_SHA", "")
    if not re.fullmatch(r"[1-9][0-9]{0,19}", run_id) or not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("workflow run identity is invalid")
    if now.tzinfo is None:
        raise ValueError("completion time must have a timezone")
    now = now.astimezone(dt.timezone.utc)
    raw = trend._read_bytes(report_path, trend.MAX_REPORT_BYTES)
    report = trend._parse_json(raw)
    trend.validate(report)
    if report["source"]["commit"] != source_commit:
        raise ValueError("report source differs from the workflow commit")
    year, week, _ = now.isocalendar()
    if report["week"] != f"{year:04d}-W{week:02d}":
        return False
    metadata = {"run_id": run_id, "branch": "main", "status": "completed",
                "completed_at": now.isoformat().replace("+00:00", "Z"),
                "source_commit": source_commit, "report_sha256": hashlib.sha256(raw).hexdigest()}
    sidecar = Path(str(report_path) + ".meta")
    if sidecar.is_symlink():
        raise ValueError("refusing to overwrite metadata symlink")
    sidecar.write_text(json.dumps(metadata, sort_keys=True) + "\n")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--github-output", type=Path)
    args = parser.parse_args(argv)
    try:
        ready = stamp(args.report, env=os.environ, now=dt.datetime.now(dt.timezone.utc))
    except (OSError, ValueError) as error:
        print(f"trend metadata: {error}", file=sys.stderr)
        return 1
    if args.github_output:
        with args.github_output.open("a") as stream:
            stream.write(f"ready={str(ready).lower()}\n")
    if not ready:
        print("trend metadata: report week differs from this run week; manual reproduction is excluded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
