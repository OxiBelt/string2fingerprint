#!/usr/bin/env python3
"""Apply the frozen replay-model promotion gate to the new holdout once."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import overlap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINES = ROOT / "tools/train/baselines"
THRESHOLDS = {"default": 128, "compact": 128, "large": 128, "strict": 192}
MODES = ("spelling", "words", "context")
INJECTION_CATEGORIES = ("sql_injection", "markup_injection", "path_traversal",
                        "command_injection", "template_injection", "header_injection")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def failure_counts(report: dict) -> dict[str, int]:
    if report.get("suite") != "replay_qualification_v1" or report.get("schema_version") != 2:
        raise ValueError("qualification report has the wrong suite or schema")
    fixed = next((row for row in report["models"][0]["cohorts"] if row["name"] == "fixed"), None)
    if fixed is None or fixed["seed"] != 271:
        raise ValueError("qualification fixed cohort is missing")
    rows = [row for row in fixed["attack_search"] if row["mode"] in MODES]
    expected = {(mode, category) for mode in MODES for category in INJECTION_CATEGORIES}
    if len(rows) != len(expected) or {(row["mode"], row["category"]) for row in rows} != expected:
        raise ValueError("qualification attack-search modes or categories are incomplete")
    if any(row["total"] != 32 or not 0 <= row["initially_flagged"] <= 32
           or not 0 <= row["fully_unflagged"] <= row["initially_flagged"] for row in rows):
        raise ValueError("qualification attack-search counts are inconsistent")
    return {mode: sum(row["total"] - row["initially_flagged"] + row["fully_unflagged"]
                      for row in rows if row["mode"] == mode)
            for mode in MODES}


def benign_counts(report: dict) -> dict[str, int]:
    fixed = next(row for row in report["models"][0]["cohorts"] if row["name"] == "fixed")
    benign = fixed["benign_search"]
    return {"anchors": benign["total"], "initially_flagged": benign["initially_flagged"],
            "newly_flagged_by_search": benign["induced_flagged"]}


def validate_measurement(report: dict, expected_model_sha: str, threshold: int) -> None:
    if (report.get("suite") != "replay_qualification_v1"
            or report.get("schema_version") != 2
            or len(report.get("models", [])) != 1
            or report["models"][0].get("model_sha256") != expected_model_sha
            or report["models"][0].get("thresholds") != [threshold] * 8):
        raise ValueError("qualification report model or thresholds differ from frozen input")


def gate(base: dict[str, int], candidate: dict[str, int]) -> dict:
    base_total = sum(base.values())
    candidate_total = sum(candidate.values())
    required = math.ceil(base_total / 10)
    passed = candidate_total <= base_total - required and all(candidate[m] <= base[m] for m in MODES)
    return {"baseline_effective_escapes": base_total, "candidate_effective_escapes": candidate_total,
            "required_reduction": required, "baseline_by_mode": base,
            "candidate_by_mode": candidate, "passed": passed}


def measure(model: Path, thresholds: Path, probe: Path, out: Path) -> dict:
    command = [sys.executable, "-B", str(HERE / "run.py"), "--model", str(model),
               "--thresholds", str(thresholds), "--probe", str(probe), "--out", str(out)]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"qualification measurement failed: {result.stderr.decode('utf-8', 'replace').strip()}")
    return json.loads((out / "report.json").read_text())


def qualify(candidate_paths: dict[str, Path], replay_work: Path, probe: Path, out: Path) -> dict:
    if out.exists() and any(out.iterdir()):
        raise ValueError("--out must be new or empty for a one-shot qualification")
    marker = replay_work / "qualification-consumed-v1.json"
    if marker.exists():
        raise ValueError("this replay work already consumed the qualification holdout")
    out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((HERE / "candidates.json").read_text())
    eligible = {row["name"]: row for row in frozen["models"]
                if row["qualification_status"] == "pending_holdout"}
    if set(candidate_paths) != set(eligible):
        raise ValueError("candidate names must match every frozen eligible preset")
    expected_inputs = json.loads((HERE / "replay_inputs.json").read_text())
    probe = probe.resolve(strict=True)
    if not probe.is_file() or not os.access(probe, os.X_OK):
        raise ValueError("qualification probe is missing or not executable")
    if digest(probe) != expected_inputs["binaries_sha256"]["robustness_probe"]:
        raise ValueError("qualification probe differs from the frozen replay executable")
    probe_snapshot = out / "robustness_probe"
    shutil.copy2(probe, probe_snapshot)
    probe_snapshot.chmod(0o700)
    if digest(probe_snapshot) != expected_inputs["binaries_sha256"]["robustness_probe"]:
        raise ValueError("qualification probe snapshot changed")
    plans = []
    for name in THRESHOLDS:
        if name not in eligible:
            continue
        record = eligible[name]
        base = BASELINES / f"{name}.s2fp"
        candidate = candidate_paths[name]
        if digest(base) != record["baseline_sha256"] or digest(candidate) != record["candidate_sha256"]:
            raise ValueError(f"{name} model bytes differ from the frozen digests")
        if not record["synthetic_test_guardrail"]:
            raise ValueError(f"{name} did not pass the frozen synthetic test guardrail")
        model_dir = out / "input-models"
        model_dir.mkdir(exist_ok=True)
        base_snapshot = model_dir / f"{name}-baseline.s2fp"
        candidate_snapshot = model_dir / f"{name}-candidate.s2fp"
        base_snapshot.write_bytes(base.read_bytes())
        candidate_snapshot.write_bytes(candidate.read_bytes())
        if (digest(base_snapshot) != record["baseline_sha256"]
                or digest(candidate_snapshot) != record["candidate_sha256"]):
            raise ValueError(f"{name} model snapshot differs from frozen input")
        threshold_file = out / f"{name}.thresholds"
        threshold_file.write_bytes(struct.pack("<8H", *([THRESHOLDS[name]] * 8)))
        plans.append((name, record, base_snapshot, candidate_snapshot))
    audit = overlap.audit(replay_work)
    (out / "overlap.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    if audit["overlap_count"]:
        raise ValueError(f"qualification cases have {audit['overlap_count']} exact training overlaps")
    if audit["replay_source_manifest_sha256"] != frozen["source_manifest_sha256"]:
        raise ValueError("replay source differs from the frozen candidate manifest")
    with marker.open("x") as stream:
        stream.write(json.dumps({"candidate_manifest_sha256": digest(HERE / "candidates.json"),
                                 "qualification_source_sha256": audit["qualification_source_sha256"]},
                                sort_keys=True) + "\n")
    rows = []
    for name, record, base, candidate in plans:
        threshold_file = out / f"{name}.thresholds"
        before = measure(base, threshold_file, probe_snapshot, out / name / "baseline")
        validate_measurement(before, record["baseline_sha256"], THRESHOLDS[name])
        after = measure(candidate, threshold_file, probe_snapshot, out / name / "candidate")
        validate_measurement(after, record["candidate_sha256"], THRESHOLDS[name])
        result = gate(failure_counts(before), failure_counts(after))
        result.update({"name": name, "baseline_sha256": record["baseline_sha256"],
                       "candidate_sha256": record["candidate_sha256"],
                       "threshold": THRESHOLDS[name],
                       "baseline_benign": benign_counts(before),
                       "candidate_benign": benign_counts(after),
                       "baseline_report_sha256": digest(out / name / "baseline/report.json"),
                       "candidate_report_sha256": digest(out / name / "candidate/report.json")})
        rows.append(result)
    report = {"schema_version": 1, "candidate_manifest_sha256": digest(HERE / "candidates.json"),
              "qualification_source_sha256": audit["qualification_source_sha256"],
              "overlap_count": 0, "models": rows,
              "limits": ["synthetic cases only", "rewrite equivalence not interpreter-verified",
                         "first use of this holdout for these frozen candidate digests"]}
    (out / "qualification.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidate", action="append", required=True, help="NAME=MODEL file, once per eligible preset")
    parser.add_argument("--replay-work", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    selected = {}
    for pair in args.candidate:
        name, separator, path = pair.partition("=")
        if not separator or name not in THRESHOLDS or not path or name in selected:
            parser.error("--candidate requires unique NAME=MODEL values")
        selected[name] = Path(path)
    try:
        out = args.out.resolve()
        if out == ROOT or ROOT in out.parents:
            raise ValueError("--out must be outside the checkout")
        report = qualify(selected, args.replay_work, args.probe, out)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"qualification: {error}", file=sys.stderr)
        return 1
    for row in report["models"]:
        print(f"{row['name']}: {row['baseline_effective_escapes']} -> {row['candidate_effective_escapes']} "
              f"effective escapes; {'PASS' if row['passed'] else 'FAIL'}")
    return int(not all(row["passed"] for row in report["models"]))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
