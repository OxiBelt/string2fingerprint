#!/usr/bin/env python3
"""Gate bounded replay-generated candidates against each CPU's recipe baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import ci_gate
import compare
import run


PRESET_MODELS = {"default": "balanced", "compact": "fast", "large": "thorough", "strict": "strict"}
ARCHES = {"x86_64", "aarch64"}
BASELINES = run.ROOT / "tools/robustness/baselines"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Path, limit: int = 2 * 1024 * 1024) -> dict:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("replay report exceeds 2 MiB")
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("replay report must be an object")
    return value


def _metadata(replay: dict, preset: str, run_dir: Path) -> dict:
    if replay.get("schema_version") != 1 or not isinstance(replay.get("recipe"), dict):
        raise ValueError("invalid replay report schema")
    entries = replay.get("models")
    if (not isinstance(entries, list) or not 1 <= len(entries) <= len(PRESET_MODELS) or
            any(not isinstance(entry, dict) or entry.get("name") not in PRESET_MODELS for entry in entries) or
            len({entry["name"] for entry in entries}) != len(entries) or
            preset not in {entry["name"] for entry in entries}):
        raise ValueError("replay report has the wrong model")
    row = next(entry for entry in entries if entry["name"] == preset)
    if row.get("selected_path") != f"selected/{preset}.s2fp":
        raise ValueError("replay selected an unexpected path")
    selected = run_dir / row["selected_path"]
    data = run.read_bounded(selected, run.MAX_MODEL_FILE_BYTES)
    if row.get("selected_sha256") != _sha(data):
        raise ValueError("replay selected-model digest mismatch")
    if type(row.get("test_guardrail")) is not bool:
        raise ValueError("replay test guardrail is missing")
    source = replay.get("source_sha256")
    if not isinstance(source, str) or len(source) != 64 or any(c not in "0123456789abcdef" for c in source):
        raise ValueError("invalid replay source digest")
    recipe = json.dumps(replay["recipe"], sort_keys=True, separators=(",", ":")).encode()
    return {"recipe_sha256": _sha(recipe), "source_sha256": source,
            "selected_sha256": row["selected_sha256"], "test_guardrail": row["test_guardrail"]}


def _parent_baseline(relative: str) -> dict | None:
    exists = subprocess.run(["git", "cat-file", "-e", f"HEAD^1:{relative}"],
                            cwd=run.ROOT, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL).returncode == 0
    if not exists:
        return None
    value = json.loads(ci_gate._parent_bytes(relative, 2 * 1024 * 1024))
    if not isinstance(value, dict):
        raise ValueError("parent replay baseline is invalid")
    return value


def _write_result(out: Path, result: dict, preset: str, arch: str) -> None:
    (out / "comparison.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    lines = ["# Replay smoke candidate drift", "",
             f"Preset: `{preset}`; architecture: `{arch}`; result: **{'PASS' if result['passed'] else 'FAIL'}**.", ""]
    if result.get("bootstrap"):
        lines.append("First reviewed recipe baseline; no older comparable candidate is available.")
    elif result.get("incomparable"):
        lines.append("Suite version changed; the prior recipe baseline is not comparable and requires independent review.")
    else:
        for row in result["models"]:
            lines.append(f"Effective escapes: {row['base_metrics']['E']} → {row['current_metrics']['E']}; "
                         f"benign anchors: {row['base_metrics']['B']} → {row['current_metrics']['B']}.")
            lines.extend(f"- {failure}" for failure in row["failures"])
    lines += ["", "Synthetic recipe monitoring only; these candidate bytes are not promoted or uploaded.", ""]
    (out / "comparison.md").write_text("\n".join(lines))


def gate_replay(work: Path, preset: str, arch: str, probe: Path, out: Path, *, is_pr: bool) -> dict:
    if preset not in PRESET_MODELS or arch not in ARCHES:
        raise ValueError("unknown preset or architecture")
    out = out.resolve()
    if out == run.ROOT or run.ROOT in out.parents:
        raise ValueError("output must be outside the checkout")
    out.mkdir(parents=True, exist_ok=True)
    run_dir = work.resolve() / "runs/run-001"
    if (run_dir / "complete").read_text() != "complete\n":
        raise ValueError("replay attempt is incomplete")
    replay = _read_json(run_dir / "replay-report.json")
    metadata = _metadata(replay, preset, run_dir)
    selected = run_dir / f"selected/{preset}.s2fp"
    threshold = run_dir / f"{preset}.thresholds"
    threshold_bytes = run.read_bounded(threshold, 16)
    if len(threshold_bytes) != 16 or any(int.from_bytes(threshold_bytes[i:i + 2], "little") !=
                                          run.PRESETS[PRESET_MODELS[preset]][1]
                                          for i in range(0, 16, 2)):
        raise ValueError("replay threshold file differs from the preset")
    report_dir = out / "measurement"
    command = [sys.executable, "-B", str(run.ROOT / "tools/robustness/run.py"),
               "--profile", "smoke", "--model", str(selected),
               "--thresholds", str(threshold), "--probe", str(probe), "--out", str(report_dir)]
    completed = subprocess.run(command, cwd=run.ROOT, capture_output=True, check=False)
    if completed.returncode:
        raise ValueError("replay candidate measurement failed")
    snapshot = compare.extract_snapshot(_read_json(report_dir / "report.json"), run.evaluation_digest())
    snapshot["models"][0]["name"] = PRESET_MODELS[preset]
    record = {"schema_version": 1, "preset": preset, "arch": arch,
              "snapshot": snapshot, "replay": metadata}
    snapshot_path = out / "snapshot.json"
    snapshot_path.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    relative = f"tools/robustness/baselines/replay-smoke-{arch}-{preset}.json"
    expected = _read_json(run.ROOT / relative)
    if record != expected:
        raise ValueError("checked-in replay baseline does not match this recipe measurement")
    previous = _parent_baseline(relative) if is_pr else expected
    if previous is None:
        result = {"schema_version": 1, "passed": True, "bootstrap": True,
                  "preset": preset, "arch": arch, "models": []}
    elif (previous.get("preset") != preset or previous.get("arch") != arch or
          not isinstance(previous.get("snapshot"), dict) or not isinstance(previous.get("replay"), dict)):
        raise ValueError("parent replay baseline has the wrong role or shape")
    elif previous["snapshot"].get("evaluation_sha256") != snapshot["evaluation_sha256"]:
        if (type(previous["snapshot"].get("suite_version")) is not int or
                snapshot["suite_version"] <= previous["snapshot"]["suite_version"]):
            raise ValueError("evaluation changed without a suite-version bump")
        result = {"schema_version": 1, "passed": True, "incomparable": True,
                  "preset": preset, "arch": arch, "models": []}
    else:
        result = compare.compare(previous["snapshot"], snapshot)
        result["preset"] = preset
        result["arch"] = arch
        if previous["replay"].get("test_guardrail") is True and not metadata["test_guardrail"]:
            result["passed"] = False
            result["models"][0]["passed"] = False
            result["models"][0]["failures"].append("replay test guardrail regressed")
    _write_result(out, result, preset, arch)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--preset", choices=tuple(PRESET_MODELS), required=True)
    parser.add_argument("--arch", choices=tuple(ARCHES), required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pr", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = gate_replay(args.work, args.preset, args.arch, args.probe, args.out, is_pr=args.pr)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"replay gate: {error}", file=sys.stderr)
        return 1
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
