from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import replay_sources
from corpus import Record


class ReplaySourcesTests(unittest.TestCase):
    def test_synthetic_batches_are_bounded_and_manifest_has_no_payloads(self):
        fixtures = [Record((f"payload-{bit}-{i}".encode()), 1 << bit, "attack", -1, carrier)
                    for bit in range(2, 8) for i, carrier in enumerate(("query", "form", "bare", "query"))]
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(replay_sources.corpus, "generate_records", return_value=iter(fixtures)):
            manifest = replay_sources.prepare_sources(Path(temp), seed=9, count=24, rounds=2, anchors_per_category=2)
            self.assertEqual(sum(batch["count"] for batch in manifest["batches"]), 24)
            self.assertNotIn("payload-2-0", json.dumps(manifest))
            seen = set()
            for batch in manifest["batches"]:
                data = (Path(temp) / batch["path"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), batch["sha256"])
                offset = 0
                payloads = []
                while offset < len(data):
                    length, _ = struct.unpack_from("<IB", data, offset)
                    offset += 5
                    payloads.append(data[offset:offset + length])
                    offset += length
                self.assertEqual(len(payloads), batch["count"])
                seen.update(payloads)
            self.assertEqual(len(seen), 24)

    def test_underfilled_category_fails(self):
        fixtures = [Record(b"candidate", 1 << 2, "attack", -1, "query")]
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(replay_sources.corpus, "generate_records", return_value=iter(fixtures)):
            with self.assertRaisesRegex(ValueError, "underfilled"):
                replay_sources.prepare_sources(Path(temp), count=1, rounds=1, anchors_per_category=1)

    def test_evaluation_payloads_are_excluded_before_selection(self):
        fixtures = [Record(f"anchor-{bit}-{i}".encode(), 1 << bit, "attack", -1, "bare")
                    for bit in range(2, 8) for i in range(3)]
        excluded = {f"anchor-{bit}-0".encode() for bit in range(2, 8)}
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(replay_sources.corpus, "generate_records", return_value=iter(fixtures)):
            manifest = replay_sources.prepare_sources(Path(temp), count=len(fixtures), rounds=1,
                                                      anchors_per_category=2, excluded_payloads=excluded)
            selected = {payload for batch in manifest["batches"]
                        for _mask, payload in _records((Path(temp) / batch["path"]).read_bytes())}
            self.assertFalse(selected & excluded)
            self.assertEqual(len(selected), 12)

    def test_external_manifest_and_binary_are_verified(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_path, manifest_path = root / "external.bin", root / "external.json"
            data = struct.pack("<IB", 9, 1 << 2) + b"malformed"
            data_path.write_bytes(data)
            manifest = {"schema_version": 1, "source_id": "reviewed-v1", "sha256": hashlib.sha256(data).hexdigest(),
                        "record_count": 1, "carrier": "query", "reviewed_by": "reviewer", "review_statement": "checked corpus"}
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with mock.patch.object(replay_sources.corpus, "generate_records", return_value=iter(())):
                with self.assertRaisesRegex(ValueError, "underfilled"):
                    replay_sources.prepare_sources(root / "out", count=0, rounds=1, anchors_per_category=1,
                                                   external_corpus=data_path, external_manifest=manifest_path)
            manifest["record_count"] = 2
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "record count"):
                replay_sources._external(data_path, manifest_path)

    def test_external_digest_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_path, manifest_path = root / "x.bin", root / "x.json"
            data_path.write_bytes(struct.pack("<IB", 2, 4) + b"ab")
            manifest_path.write_text(json.dumps({"schema_version": 1, "source_id": "x", "sha256": "0" * 64,
                "record_count": 1, "carrier": "other", "reviewed_by": "reviewer", "review_statement": "reviewed"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                replay_sources._external(data_path, manifest_path)

    def test_external_manifest_size_and_review_fields_are_bounded(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_path, manifest_path = root / "x.bin", root / "x.json"
            data = struct.pack("<IB", 2, 4) + b"ab"
            data_path.write_bytes(data)
            manifest = {"schema_version": 1, "source_id": "x", "sha256": hashlib.sha256(data).hexdigest(),
                        "record_count": 1, "carrier": "other", "reviewed_by": "reviewer",
                        "review_statement": "reviewed"}
            manifest_path.write_bytes(b" " * (replay_sources.MAX_MANIFEST_BYTES + 1))
            with self.assertRaisesRegex(ValueError, "manifest exceeds"):
                replay_sources._external(data_path, manifest_path)
            manifest["review_statement"] = "a" * 1025
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "review metadata"):
                replay_sources._external(data_path, manifest_path)


def _records(data: bytes):
    offset = 0
    while offset < len(data):
        length, mask = struct.unpack_from("<IB", data, offset)
        offset += 5
        yield mask, data[offset:offset + length]
        offset += length


if __name__ == "__main__":
    unittest.main()
