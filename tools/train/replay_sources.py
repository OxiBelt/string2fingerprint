"""Prepare reviewed, bounded source batches for replay mining."""
from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path
from typing import Any

import benign
import corpus

_RECORD = struct.Struct("<IB")
_CATEGORIES = dict(zip((1 << bit for bit in range(2, 8)), (
    "sql_injection", "markup_injection", "path_traversal",
    "command_injection", "template_injection", "header_injection",
)))
_CARRIERS = ("query", "form", "other")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z", re.ASCII)
MAX_EXTERNAL_BYTES = 256 * 1024 * 1024
MAX_EXTERNAL_RECORDS = 1_000_000
MAX_MANIFEST_BYTES = 16 * 1024


def _carrier(value: str) -> str:
    return value if value in ("query", "form") else "other"


def _external(path: Path, manifest_path: Path) -> tuple[list[tuple[bytes, int, str]], dict[str, Any]]:
    with manifest_path.open("rb") as stream:
        manifest_bytes = stream.read(MAX_MANIFEST_BYTES + 1)
    if len(manifest_bytes) > MAX_MANIFEST_BYTES:
        raise ValueError("external manifest exceeds size limit")
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    required = {"schema_version", "source_id", "sha256", "record_count", "carrier", "reviewed_by", "review_statement"}
    if not isinstance(manifest, dict) or set(manifest) != required:
        raise ValueError("external manifest fields do not match schema")
    if manifest["schema_version"] != 1 or not isinstance(manifest["source_id"], str) or not _IDENTIFIER.fullmatch(manifest["source_id"]):
        raise ValueError("invalid external source identity")
    if (manifest["carrier"] not in _CARRIERS
            or not isinstance(manifest["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", manifest["sha256"])
            or not isinstance(manifest["reviewed_by"], str) or not 1 <= len(manifest["reviewed_by"].strip()) <= 128
            or not isinstance(manifest["review_statement"], str)
            or not 1 <= len(manifest["review_statement"].strip()) <= 1024):
        raise ValueError("invalid external source review metadata")
    with path.open("rb") as stream:
        data = stream.read(MAX_EXTERNAL_BYTES + 1)
    if len(data) > MAX_EXTERNAL_BYTES:
        raise ValueError("external source exceeds size limit")
    digest = hashlib.sha256(data).hexdigest()
    if manifest["sha256"] != digest:
        raise ValueError("external source digest mismatch")
    if type(manifest["record_count"]) is not int or not 0 <= manifest["record_count"] <= MAX_EXTERNAL_RECORDS:
        raise ValueError("external source record count or binary format mismatch")
    records = []
    offset = 0
    for _ in range(manifest["record_count"]):
        if offset + _RECORD.size > len(data):
            raise ValueError("external source record count or binary format mismatch")
        length, mask = _RECORD.unpack_from(data, offset)
        if not 2 <= length <= 512:
            raise ValueError("external source payload length out of bounds")
        offset += _RECORD.size
        if offset + length > len(data):
            raise ValueError("external source record count or binary format mismatch")
        payload = data[offset:offset + length]
        offset += length
        category = _CATEGORIES.get(mask)
        if category and length <= 256 and not benign.is_malformed(payload):
            records.append((payload, mask, manifest["carrier"]))
    if offset != len(data):
        raise ValueError("external source record count or binary format mismatch")
    return records, {"source_id": manifest["source_id"], "sha256": digest, "record_count": manifest["record_count"]}


def prepare_sources(work: Path, *, seed: int = 11, count: int = 300000, rounds: int = 3,
                    anchors_per_category: int = 2048, external_corpus: Path | None = None,
                    external_manifest: Path | None = None,
                    excluded_payloads: set[bytes] | None = None) -> dict[str, Any]:
    """Select distinct one-label injection payloads and write replay source batches."""
    if count < 0 or rounds < 1 or anchors_per_category < 1:
        raise ValueError("count must be nonnegative and rounds and anchors_per_category positive")
    if (external_corpus is None) != (external_manifest is None):
        raise ValueError("external corpus and manifest must be provided together")
    excluded = excluded_payloads or set()
    candidates: dict[int, dict[bytes, tuple[bytes, str]]] = {mask: {} for mask in _CATEGORIES}
    source_hash = hashlib.sha256()
    for index, record in enumerate(corpus.generate_records(seed, count)):
        raw = _RECORD.pack(len(record.payload), record.mask) + record.payload
        source_hash.update(raw)
        if (record.kind != "attack" or record.mask not in candidates or not 2 <= len(record.payload) <= 256
                or benign.is_malformed(record.payload) or record.payload in excluded):
            continue
        ordering = hashlib.sha256(f"synthetic:{seed}:{index}".encode("ascii")).digest()
        candidates[record.mask].setdefault(record.payload, (ordering, _carrier(record.carrier)))
    external_digest = None
    if external_corpus is not None and external_manifest is not None:
        extra, external_digest = _external(Path(external_corpus), Path(external_manifest))
        for index, (payload, mask, carrier) in enumerate(extra):
            if payload in excluded:
                raise ValueError("external source overlaps evaluation data")
            ordering = hashlib.sha256(f"{external_digest['source_id']}:{index}".encode("ascii")).digest()
            candidates[mask].setdefault(payload, (ordering, carrier))
    labels_of: dict[bytes, set[int]] = {}
    for mask, pool in candidates.items():
        for payload in pool:
            labels_of.setdefault(payload, set()).add(mask)
    for mask, pool in candidates.items():
        for payload in tuple(pool):
            if len(labels_of[payload]) != 1:
                del pool[payload]
    total = rounds * anchors_per_category
    selected: dict[int, list[tuple[bytes, str]]] = {}
    for mask, pool in candidates.items():
        ordered = sorted(pool.items(), key=lambda item: (item[1][0], item[0]))
        if len(ordered) < total:
            raise ValueError(f"underfilled category {_CATEGORIES[mask]}: need {total}, found {len(ordered)}")
        selected[mask] = [(payload, info[1]) for payload, info in ordered[:total]]
    root = Path(work) / "sources"
    root.mkdir(parents=True, exist_ok=True)
    batches = []
    for mask, category in _CATEGORIES.items():
        for round_index in range(rounds):
            grouped: dict[str, list[bytes]] = {carrier: [] for carrier in _CARRIERS}
            start = round_index * anchors_per_category
            for payload, carrier in selected[mask][start:start + anchors_per_category]:
                grouped[carrier].append(payload)
            for carrier, payloads in grouped.items():
                if not payloads:
                    continue
                rel = f"round-{round_index + 1}/{category}-{carrier}.bin"
                destination = root / rel
                destination.parent.mkdir(parents=True, exist_ok=True)
                data = b"".join(_RECORD.pack(len(payload), mask) + payload for payload in payloads)
                destination.write_bytes(data)
                batches.append({"round": round_index + 1, "category": category, "carrier": carrier,
                                "path": str(Path("sources") / rel), "sha256": hashlib.sha256(data).hexdigest(), "count": len(payloads)})
    return {"batches": batches, "synthetic": {"seed": seed, "count": count, "sha256": source_hash.hexdigest(),
                                              "excluded_payloads": len(excluded)},
            "external": external_digest}
