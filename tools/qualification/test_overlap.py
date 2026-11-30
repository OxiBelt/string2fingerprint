"""Require frozen replay inputs before accepting holdout isolation."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import overlap


class ReplayInputAuditTests(unittest.TestCase):
    def test_external_source_must_match_the_declared_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            self.assertIsNone(overlap.external_payloads(work, {"external": None}))
            source = work / "external-retained.bin"
            source.write_bytes(overlap.replay.encode([(0, b"benign")]))
            with self.assertRaisesRegex(ValueError, "unexpected external"):
                overlap.external_payloads(work, {"external": None})
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            self.assertEqual(overlap.external_payloads(work, {"external": {"sha256": digest}}), [b"benign"])
            source.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest differs"):
                overlap.external_payloads(work, {"external": {"sha256": digest}})

    def test_completed_candidate_requires_all_three_exact_replay_buffers(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            run = work / "runs/run-001"
            selected = run / "selected"
            selected.mkdir(parents=True)
            model = b"model"
            candidate_sha = hashlib.sha256(model).hexdigest()
            (selected / "default.s2fp").write_bytes(model)
            source_sha = "a" * 64
            binary_hashes = {"train": "b" * 64}
            (run / "replay-report.json").write_text(json.dumps({"source_sha256": source_sha,
                "binaries_sha256": binary_hashes,
                "models": [{"name": "default", "selected_sha256": candidate_sha}]}))
            (run / "complete").write_text("complete\n")
            expected = {}
            for number in (1, 2, 3):
                name = f"round-{number}"
                path = run / "mined/default" / name / "buffer.bin"
                path.parent.mkdir(parents=True)
                data = overlap.replay.encode([(4, f"attack-{number}".encode())])
                path.write_bytes(data)
                expected[name] = hashlib.sha256(data).hexdigest()
            spec = {"round_buffers_sha256": expected}
            self.assertEqual(set(overlap.verified_buffers(work, "default", candidate_sha, spec, source_sha, binary_hashes)),
                             set(expected))
            (run / "mined/default/round-2/buffer.bin").unlink()
            with self.assertRaisesRegex(ValueError, "missing or changed"):
                overlap.verified_buffers(work, "default", candidate_sha, spec, source_sha, binary_hashes)


if __name__ == "__main__":
    unittest.main()
