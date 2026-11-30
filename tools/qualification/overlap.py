#!/usr/bin/env python3
"""Audit exact-byte isolation of the frozen replay qualification cases."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ROOT / "tools/train"))
import cases
import dataset
import replay

FIXED_SEED = 271
ROTATING_SEED = 202649


def old_cases():
    path = ROOT / "tools/robustness/cases.py"
    spec = importlib.util.spec_from_file_location("old_robustness_cases", path)
    if spec is None or spec.loader is None:
        raise ValueError("current robustness cases are unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def audit(replay_work: Path) -> dict:
    challenge = {case.payload for seed in (FIXED_SEED, ROTATING_SEED)
                 for case in cases.generate("full", seed)}
    if not challenge:
        raise ValueError("qualification suite is empty")
    overlaps = []
    counts = {}

    def scan(source: str, rows) -> None:
        count = 0
        for index, payload in enumerate(rows):
            if payload in challenge:
                overlaps.append({"source": source, "index": index})
            count += 1
        counts[source] = count

    config = json.loads((ROOT / "tools/train/models.json").read_text())
    for name, split in config["data"]["splits"].items():
        scan(name, (payload for payload, _mask in dataset.compose(
            split["seed"], split["count"], config["data"]["join_rate"])))
        if counts[name] != split["count"]:
            raise ValueError(f"{name} split count changed")
    scan("development_attacks", (line.split(b"\t", 1)[-1]
        for line in (ROOT / "tests/data/attacks.tsv").read_bytes().splitlines()))
    scan("development_benign", (ROOT / "tests/data/benign.txt").read_bytes().splitlines())
    older = old_cases()
    for name, seed in (("old_fixed", 17), ("old_rotating_2026_W48", 202648)):
        scan(name, (case.payload for case in older.generate("full", seed)))

    manifest_path = replay_work / "source-manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    for index, batch in enumerate(manifest["batches"]):
        path = replay_work / batch["path"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != batch["sha256"]:
            raise ValueError("replay source batch digest changed")
        scan(f"replay_source_{index}", (payload for _mask, payload in replay.records(data, max_bytes=256)))
    for name in ("clean", "external-retained"):
        path = replay_work / f"{name}.bin"
        if path.is_file():
            scan(name, (payload for _mask, payload in replay.records(path.read_bytes())))
    for path in sorted((replay_work / "runs").glob("run-*/mined/*/round-*/buffer.bin")):
        scan(str(path.relative_to(replay_work)),
             (payload for _mask, payload in replay.records(path.read_bytes(), max_bytes=512)))
    return {"schema_version": 1, "qualification_source_sha256": hashlib.sha256(
        (HERE / "cases.py").read_bytes()).hexdigest(),
        "replay_source_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "seeds": {"fixed": FIXED_SEED, "rotating": ROTATING_SEED},
        "unique_qualification_payloads": len(challenge), "source_counts": counts,
        "overlap_count": len(overlaps), "overlaps": overlaps}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replay-work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        out = args.out.resolve()
        if out == ROOT or ROOT in out.parents:
            raise ValueError("--out must be outside the checkout")
        result = audit(args.replay_work)
        out.mkdir(parents=True, exist_ok=True)
        (out / "overlap.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    except (OSError, ValueError, KeyError) as error:
        print(f"qualification overlap: {error}", file=sys.stderr)
        return 1
    print(f"qualification overlap: checked {sum(result['source_counts'].values())} records; "
          f"{result['overlap_count']} exact matches")
    return int(result["overlap_count"] != 0)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
