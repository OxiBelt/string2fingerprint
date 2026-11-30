#!/usr/bin/env python3
"""Gate optional tracked candidate models against their shipped base presets."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import candidates
import ci_gate
import compare
import run


def gate_candidates(probe: Path, out: Path) -> dict:
    out = out.resolve()
    if out == run.ROOT or run.ROOT in out.parents:
        raise ValueError("output must be outside the checkout")
    out.mkdir(parents=True, exist_ok=True)
    selected = candidates.load_candidates()
    result = {"schema_version": 1, "suite_version": run.SUITE_VERSION,
              "evaluation_sha256": run.evaluation_digest(), "candidate_count": len(selected),
              "models": [], "passed": True}
    baseline = None
    if selected:
        baseline = ci_gate._parent_baseline("smoke")
        if baseline.get("evaluation_sha256") != result["evaluation_sha256"]:
            if (type(baseline.get("suite_version")) is not int or
                    run.SUITE_VERSION <= baseline["suite_version"]):
                raise ValueError("evaluation changed without a suite-version bump")
            baseline = ci_gate._remeasure_parent("smoke", baseline, probe, out)
    snapshots = []
    cohort_identity = None
    for candidate in selected:
        report_dir = out / candidate.target
        command = [sys.executable, "-B", str(run.ROOT / "tools/robustness/run.py"),
                   "--profile", "smoke", "--model", str(candidate.model_path),
                   "--thresholds", str(candidate.thresholds_path),
                   "--probe", str(probe), "--out", str(report_dir)]
        completed = subprocess.run(command, cwd=run.ROOT, capture_output=True, check=False)
        if completed.returncode:
            raise ValueError(f"candidate measurement failed for {candidate.target}")
        snapshot = compare.extract_snapshot(json.loads((report_dir / "report.json").read_text()),
                                            result["evaluation_sha256"])
        identity = {key: snapshot[key] for key in
                    ("profile", "search_budget", "seed", "corpus_sha256", "cases")}
        if cohort_identity is None:
            cohort_identity = identity
        elif cohort_identity != identity:
            raise ValueError("candidate measurements used different fixed cohorts")
        snapshot["models"][0]["name"] = candidate.target
        snapshots.append(snapshot["models"][0])
        measured = compare.compare(baseline, snapshot, candidate.target, candidate.target)
        entry = measured["models"][0]
        result["models"].append(entry)
        result["passed"] &= entry["passed"]
    snapshot_output = {"schema_version": 1, "suite_version": run.SUITE_VERSION,
                       "evaluation_sha256": result["evaluation_sha256"],
                       "cohort": cohort_identity, "models": snapshots}
    (out / "candidate-snapshot.json").write_text(json.dumps(snapshot_output, sort_keys=True, indent=2) + "\n")
    (out / "candidate-comparison.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    lines = ["# PR-supplied candidate comparison", "",
             f"Candidates: {len(selected)}; result: **{'PASS' if result['passed'] else 'FAIL'}**.", "",
             "| Target preset | Effective escapes | Benign anchors | Result |",
             "| --- | ---: | ---: | --- |"]
    for entry in result["models"]:
        lines.append(f"| {entry['current_model']} | {entry['base_metrics']['E']} → {entry['current_metrics']['E']} | "
                     f"{entry['base_metrics']['B']} → {entry['current_metrics']['B']} | "
                     f"{'PASS' if entry['passed'] else 'FAIL'} |")
        lines.extend(f"- {failure}" for failure in entry["failures"])
    lines += ["", "Synthetic development canary only; promotion requires the separate one-shot holdout.", ""]
    (out / "candidate-comparison.md").write_text("\n".join(lines))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = gate_candidates(args.probe, args.out)
    except (OSError, ValueError, json.JSONDecodeError, subprocess.CalledProcessError) as error:
        print(f"candidate gate: {error}", file=sys.stderr)
        return 1
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
