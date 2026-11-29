#!/usr/bin/env python3
"""Check exact-byte overlap of challenge cases and current model data splits."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import cases

ROOT = Path(__file__).resolve().parents[2]
FIXED_SEED = 17


def week_seed(week: str) -> int:
    try:
        year_text, week_text = week.split("-W", 1)
        year, number = int(year_text), int(week_text)
        if f"{year:04d}-W{number:02d}" != week:
            raise ValueError
        dt.date.fromisocalendar(year, number, 1)
    except (ValueError, TypeError) as error:
        raise ValueError("week must be a valid ISO week such as 2026-W48") from error
    return year * 100 + number


def default_week() -> str:
    year, week, _ = dt.datetime.now(dt.timezone.utc).isocalendar()
    return f"{year:04d}-W{week:02d}"

TRAIN = ROOT / "tools" / "train"
sys.path.insert(0, str(TRAIN))
import dataset  # noqa: E402  (audit only; the challenge generator never imports training code)


def source_digest() -> str:
    digest = hashlib.sha256()
    for source in sorted(TRAIN.glob("*.py")):
        digest.update(source.name.encode("ascii"))
        digest.update(source.read_bytes())
    return digest.hexdigest()


def scan_records(challenge: set[bytes], records, source: str) -> tuple[int, list[dict]]:
    """Count records and return exact payload matches without storing inputs."""
    overlaps = []
    count = 0
    for index, (payload, _) in enumerate(records):
        if payload in challenge:
            overlaps.append({"source": source, "index": index})
        count += 1
    return count, overlaps


def audit(profile: str, week: str | None = None) -> dict:
    seeds = {"fixed": FIXED_SEED}
    if profile == "full":
        seeds["rotating"] = week_seed(week or default_week())
    elif week is not None:
        raise ValueError("--week applies only to the full profile")
    challenge = {case.payload for seed in seeds.values() for case in cases.generate(profile, seed)}
    config_bytes = (TRAIN / "models.json").read_bytes()
    config = json.loads(config_bytes)
    data = config["data"]
    split_counts = {}
    overlaps = []
    for name, split in data["splits"].items():
        count, matches = scan_records(challenge, dataset.compose(
            split["seed"], split["count"], data["join_rate"]), name)
        if count != split["count"]:
            raise ValueError(f"{name} split yielded {count} rather than {split['count']} records")
        split_counts[name] = count
        overlaps.extend(matches)
    for name, path in (("development_attacks", ROOT / "tests/data/attacks.tsv"),
                       ("development_benign", ROOT / "tests/data/benign.txt")):
        for index, line in enumerate(path.read_bytes().splitlines()):
            payload = line.split(b"\t", 1)[-1] if name == "development_attacks" else line
            if payload in challenge:
                overlaps.append({"source": name, "index": index})
    return {"schema_version": 1, "profile": profile, "seeds": seeds,
            "challenge_unique_payloads": len(challenge),
            "models_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "training_sources_sha256": source_digest(),
            "split_counts": split_counts, "overlap_count": len(overlaps),
            "overlaps": overlaps}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--week")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(args.profile, args.week)
        output = args.out.resolve()
        if output == ROOT or ROOT in output.parents:
            raise ValueError("--out must be outside the repository")
        output.mkdir(parents=True, exist_ok=True)
        (output / "overlap.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    except (OSError, ValueError) as error:
        print(f"robustness overlap: {error}", file=sys.stderr)
        return 1
    print(f"checked {sum(report['split_counts'].values())} model-data records; "
          f"{report['overlap_count']} exact payload overlaps")
    return int(report["overlap_count"] != 0)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
