#!/usr/bin/env python3
"""Run the one-shot independently authored replay qualification suite."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROBUSTNESS = ROOT / "tools/robustness"
FIXED_SEED = 271
ROTATING_WEEK = "2026-W49"


def runner():
    # The existing aggregate runner and its adaptive helper import `cases`.
    # This process starts with our directory first, so both use the new,
    # independently authored cases without copying report logic.
    sys.path.insert(0, str(HERE))
    sys.path.insert(1, str(ROBUSTNESS))
    spec = importlib.util.spec_from_file_location("qualification_aggregate", ROBUSTNESS / "run.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("robustness report runner is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.FIXED_SEED = FIXED_SEED
    return module


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        aggregate = runner()
        report = aggregate.run(argparse.Namespace(profile="full", week=ROTATING_WEEK,
            model=args.model, thresholds=args.thresholds, probe=args.probe, out=args.out))
        report["schema_version"] = 2
        report["suite"] = "replay_qualification_v1"
        report["limits"] = [
            "synthetic candidate measurements, not real traffic",
            "rewrite equivalence is not interpreter-verified",
            "one-shot holdout for the frozen candidate digests only",
        ]
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        markdown = aggregate.markdown(report)
        markdown = markdown.replace("# Adversarial robustness measurement\n",
            "# Replay qualification holdout\n\nSuite: `replay_qualification_v1`.\n", 1)
        (args.out / "report.md").write_text(markdown)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"qualification: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
