#!/usr/bin/env python3
"""Validate optional, PR-supplied models for robustness measurements.

The public CLI writes aggregate metadata only. Parent workflows can use
``load_candidates`` to obtain bounded model and threshold bytes after every
input has passed the same repository and digest checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TARGETS = ("fast", "balanced", "thorough", "strict")
MAX_CANDIDATES = 4
MAX_MANIFEST_BYTES = 16 * 1024
MAX_MODEL_BYTES = 4 * 1024 * 1024
THRESHOLD_BYTES = 16
MANIFEST_RELATIVE = Path("models/candidates/manifest.json")


@dataclass(frozen=True)
class Candidate:
    """A validated candidate and its fixed, repository-relative identity."""

    target: str
    model_path: Path
    thresholds_path: Path
    model_bytes: bytes
    threshold_bytes: bytes
    model_sha256: str
    thresholds_sha256: str
    thresholds: tuple[int, ...]


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("manifest contains a duplicate JSON key")
        result[key] = value
    return result


def _git_index(root: Path) -> dict[str, int]:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--stage", "-z", "--", "models/candidates"],
            check=True, capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("candidate files must be in a Git checkout") from error
    tracked: dict[str, int] = {}
    for record in result.stdout.split(b"\0"):
        if not record:
            continue
        try:
            metadata, encoded_path = record.split(b"\t", 1)
            mode_text, _object_id, stage_text = metadata.split(b" ")
            path = os.fsdecode(encoded_path)
            mode, stage = int(mode_text, 8), int(stage_text)
        except (ValueError, UnicodeError) as error:
            raise ValueError("Git returned an invalid candidate index entry") from error
        if stage != 0 or mode not in (0o100644, 0o100755):
            raise ValueError("candidate paths must be tracked regular files")
        tracked[path] = mode
    return tracked


def _regular_tracked_file(root: Path, relative: Path, tracked: dict[str, int]) -> bytes:
    relative_text = relative.as_posix()
    if relative_text not in tracked:
        raise ValueError("candidate manifest and files must be Git-tracked")
    path = root / relative
    if relative == MANIFEST_RELATIVE:
        limit = MAX_MANIFEST_BYTES
    elif relative.suffix == ".s2fp":
        limit = MAX_MODEL_BYTES
    else:
        limit = THRESHOLD_BYTES
    try:
        # O_NOFOLLOW and fstat keep the regular-file check tied to the opened
        # inode instead of relying on a separate path check.
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("candidate paths must be regular files, not symlinks")
            data = stream.read(limit + 1)
    except ValueError:
        raise
    except OSError as error:
        raise ValueError("candidate file is missing, linked, or could not be read") from error
    if len(data) > limit:
        raise ValueError("candidate file exceeds its size limit")
    return data


def _expected_entries(targets: set[str]) -> set[str]:
    return {"manifest.json"} | {
        name for target in targets for name in (f"{target}.s2fp", f"{target}.thresholds")
    }


def _check_candidate_directories(root: Path) -> None:
    models_directory = root / "models"
    candidates_directory = models_directory / "candidates"
    if models_directory.is_symlink() or (models_directory.exists() and not models_directory.is_dir()):
        raise ValueError("models directory must be a regular directory")
    if (candidates_directory.is_symlink()
            or (candidates_directory.exists() and not candidates_directory.is_dir())):
        raise ValueError("candidate directory must be a regular directory")


def _reject_unlisted_entries(root: Path, targets: set[str], tracked: dict[str, int]) -> None:
    models_directory = root / "models"
    directory = root / "models/candidates"
    if not models_directory.exists() or models_directory.is_symlink() or not models_directory.is_dir():
        raise ValueError("models directory must be a regular directory")
    if not directory.exists() and not directory.is_symlink():
        if any(name.startswith("models/candidates/") for name in tracked):
            raise ValueError("candidate index entries exist without the candidate directory")
        return
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("candidate directory must be a regular directory")
    expected = _expected_entries(targets)
    try:
        actual = {entry.name for entry in os.scandir(directory)}
    except OSError as error:
        raise ValueError("candidate directory could not be read") from error
    if actual != expected:
        raise ValueError("candidate directory contains missing or unlisted entries")
    prefix = "models/candidates/"
    indexed = {name[len(prefix):] for name in tracked if name.startswith(prefix)}
    if indexed != expected:
        raise ValueError("candidate index contains missing or unlisted files")


def load_candidates(repo_root: str | os.PathLike[str] | None = None) -> list[Candidate]:
    """Load and validate all candidates; a missing manifest means no candidates."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    root = root.resolve()
    _check_candidate_directories(root)
    manifest_path = root / MANIFEST_RELATIVE
    if not manifest_path.exists() and not manifest_path.is_symlink():
        tracked = _git_index(root)
        directory = root / "models/candidates"
        if ((directory.exists() and any(os.scandir(directory)))
                or any(name.startswith("models/candidates/") for name in tracked)):
            raise ValueError("candidate directory contains unlisted files without a manifest")
        return []

    tracked = _git_index(root)
    raw = _regular_tracked_file(root, MANIFEST_RELATIVE, tracked)
    try:
        document = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_object_without_duplicate_keys,
            parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("invalid JSON constant")),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError("candidate manifest is not valid UTF-8 JSON") from error
    if not isinstance(document, dict) or set(document) != {"schema_version", "candidates"}:
        raise ValueError("candidate manifest has unexpected or missing names")
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("candidate manifest schema_version must be 1")
    entries = document["candidates"]
    if not isinstance(entries, list) or len(entries) > MAX_CANDIDATES:
        raise ValueError("candidate manifest must contain at most four candidates")

    seen: set[str] = set()
    candidates: list[Candidate] = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"target", "model_sha256", "thresholds_sha256"}:
            raise ValueError("candidate entry has unexpected or missing names")
        target = entry["target"]
        if not isinstance(target, str) or target not in TARGETS:
            raise ValueError("candidate target must be fast, balanced, thorough, or strict")
        if target in seen:
            raise ValueError("candidate targets must be unique")
        seen.add(target)
        expected_digests = (entry["model_sha256"], entry["thresholds_sha256"])
        if any(not isinstance(value, str) or len(value) != 64
               or any(character not in "0123456789abcdef" for character in value)
               for value in expected_digests):
            raise ValueError("candidate digests must be lowercase SHA-256 hex")

        model_relative = Path("models/candidates") / f"{target}.s2fp"
        thresholds_relative = Path("models/candidates") / f"{target}.thresholds"
        model_bytes = _regular_tracked_file(root, model_relative, tracked)
        threshold_bytes = _regular_tracked_file(root, thresholds_relative, tracked)
        if len(threshold_bytes) != THRESHOLD_BYTES:
            raise ValueError("threshold file must be exactly 16 bytes")
        thresholds = tuple(int.from_bytes(threshold_bytes[i:i + 2], "little")
                           for i in range(0, THRESHOLD_BYTES, 2))
        if any(value > 256 for value in thresholds):
            raise ValueError("threshold file contains a value above 256")
        model_digest = hashlib.sha256(model_bytes).hexdigest()
        threshold_digest = hashlib.sha256(threshold_bytes).hexdigest()
        if model_digest != expected_digests[0] or threshold_digest != expected_digests[1]:
            raise ValueError("candidate file digest does not match the manifest")
        candidates.append(Candidate(target, root / model_relative, root / thresholds_relative,
                                   model_bytes, threshold_bytes, model_digest, threshold_digest,
                                   thresholds))

    _reject_unlisted_entries(root, seen, tracked)
    return candidates


def aggregate_metadata(candidates: list[Candidate]) -> dict[str, Any]:
    """Return only safe aggregate fields suitable for CI artifacts."""
    return {
        "schema_version": 1,
        "candidate_count": len(candidates),
        "targets": [candidate.target for candidate in candidates],
        "total_model_bytes": sum(len(candidate.model_bytes) for candidate in candidates),
        "total_threshold_bytes": sum(len(candidate.threshold_bytes) for candidate in candidates),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    list_parser = subparsers.add_parser("list", help="write safe aggregate candidate metadata")
    list_parser.add_argument("--out", type=Path, required=True,
                             help="JSON output path outside the repository checkout")
    arguments = parser.parse_args(argv)
    try:
        candidates = load_candidates()
        output = arguments.out.resolve()
        root = Path(__file__).resolve().parents[2]
        if output == root or root in output.parents:
            raise ValueError("aggregate output path must be outside the repository checkout")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(aggregate_metadata(candidates), sort_keys=True, indent=2) + "\n",
                          encoding="utf-8")
    except (OSError, ValueError) as error:
        print(f"candidate validation failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
