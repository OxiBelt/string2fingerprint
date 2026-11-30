#!/usr/bin/env python3
"""Verify checked-in fixed-cohort baselines and gate comparable CI reports."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import compare
import run


BASELINES = run.ROOT / "tools/robustness/baselines"


def _read_json(path: Path) -> dict:
    with path.open("rb") as stream:
        data = stream.read(2 * 1024 * 1024 + 1)
    if len(data) > 2 * 1024 * 1024:
        raise ValueError("baseline exceeds 2 MiB")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError("baseline must be an object")
    return result


def _parent_bytes(path: str, limit: int) -> bytes:
    process = subprocess.Popen(["git", "show", f"HEAD^1:{path}"], cwd=run.ROOT,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert process.stdout is not None
    data = process.stdout.read(limit + 1)
    if len(data) > limit:
        process.kill()
        process.wait()
        raise ValueError("parent file exceeds its bound")
    if process.wait() != 0:
        raise ValueError("parent file is unavailable")
    return data


def _parent_baseline(profile: str) -> dict:
    data = _parent_bytes(f"tools/robustness/baselines/shipped-{profile}.json", 2 * 1024 * 1024)
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("parent baseline must be an object")
    return value


def _canonical(report_path: Path, out: Path) -> dict:
    return compare.snapshot_file(report_path, out, run.evaluation_digest())


def _write_comparison(base: dict, current: dict, out: Path) -> dict:
    base_path = out / "base-snapshot.json"
    current_path = out / "snapshot.json"
    base_path.write_text(json.dumps(base, sort_keys=True, indent=2) + "\n")
    current_path.write_text(json.dumps(current, sort_keys=True, indent=2) + "\n")
    return compare.gate_files(base_path, current_path, out)


def _remeasure_parent(profile: str, previous: dict, probe: Path, out: Path) -> dict:
    """Score base-branch model bytes with the new evaluator on suite changes."""
    by_name = {row["name"]: row for row in previous["models"]}
    if set(by_name) != set(run.PRESETS):
        raise ValueError("parent shipped baseline has the wrong presets")
    combined = None
    with tempfile.TemporaryDirectory(prefix="s2fp-parent-models-") as directory:
        work = Path(directory)
        for preset, (model_name, _threshold) in run.PRESETS.items():
            model = by_name[preset]
            model_data = _parent_bytes(f"models/{model_name}.s2fp", run.MAX_MODEL_FILE_BYTES)
            model_path = work / f"{preset}.s2fp"
            threshold_path = work / f"{preset}.thresholds"
            model_path.write_bytes(model_data)
            values = model["thresholds"]
            if not isinstance(values, list) or len(values) != 8 or any(type(x) is not int or not 0 <= x <= 256 for x in values):
                raise ValueError("parent baseline thresholds are invalid")
            threshold_path.write_bytes(struct.pack("<8H", *values))
            report_dir = work / f"report-{preset}"
            command = [sys.executable, "-B", str(run.ROOT / "tools/robustness/run.py"),
                       "--profile", profile, "--model", str(model_path),
                       "--thresholds", str(threshold_path), "--probe", str(probe),
                       "--out", str(report_dir)]
            if profile == "full":
                command += ["--week", "2026-W49"]
            subprocess.run(command, cwd=run.ROOT, check=True, capture_output=True)
            snapshot = _canonical(report_dir / "report.json", work / f"snapshot-{preset}.json")
            snapshot["models"][0]["name"] = preset
            if combined is None:
                combined = snapshot
            else:
                for key in ("schema_version", "suite_version", "evaluation_sha256", "profile",
                            "search_budget", "seed", "corpus_sha256", "cases"):
                    if combined[key] != snapshot[key]:
                        raise ValueError("parent model cohorts disagree")
                combined["models"].extend(snapshot["models"])
    if combined is None:
        raise ValueError("no parent models")
    combined["models"].sort(key=lambda row: row["name"])
    (out / "remeasured-parent.json").write_text(json.dumps(combined, sort_keys=True, indent=2) + "\n")
    return combined


def gate_shipped(report: Path, out: Path, *, is_pr: bool, probe: Path | None = None) -> dict:
    out = out.resolve()
    if out == run.ROOT or run.ROOT in out.parents:
        raise ValueError("output must be outside the checkout")
    out.mkdir(parents=True, exist_ok=True)
    current = _canonical(report, out / "snapshot.json")
    expected = _read_json(BASELINES / f"shipped-{current['profile']}.json")
    if current != expected:
        raise ValueError("checked-in shipped baseline does not match the measured fixed cohort")
    if is_pr:
        previous = _parent_baseline(current["profile"])
        if previous.get("evaluation_sha256") != current["evaluation_sha256"]:
            if (type(previous.get("suite_version")) is not int or
                    current["suite_version"] <= previous["suite_version"]):
                raise ValueError("evaluation changed without a suite-version bump")
            if probe is None:
                raise ValueError("suite rebaseline needs the current probe")
            previous = _remeasure_parent(current["profile"], previous, probe, out)
    else:
        previous = expected
    return _write_comparison(previous, current, out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pr", action="store_true", help="compare with the PR test merge's first parent")
    parser.add_argument("--probe", type=Path, help="current executable, needed for suite rebaselines")
    args = parser.parse_args(argv)
    try:
        result = gate_shipped(args.report, args.out, is_pr=args.pr, probe=args.probe)
    except (OSError, ValueError, json.JSONDecodeError, subprocess.CalledProcessError) as error:
        print(f"robustness gate: {error}", file=sys.stderr)
        return 1
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
