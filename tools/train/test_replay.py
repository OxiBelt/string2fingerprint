"""Focused replay orchestration regressions."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import replay


class ReplayTests(unittest.TestCase):
    def test_corpus_records_reject_truncation_and_oversize(self):
        self.assertEqual(replay.records(struct.pack("<IB", 3, 4) + b"abc"), [(4, b"abc")])
        for data in (b"\x01", struct.pack("<IB", 3, 4) + b"ab", struct.pack("<IB", 65537, 4)):
            with self.subTest(data=data[:5]), self.assertRaises(ValueError):
                replay.records(data)

    def test_score_parser_checks_flags_and_preserves_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "cases.bin"
            corpus.write_bytes(replay.encode([(4, b"attack"), (0, b"benign")]))
            thresholds = root / "thresholds"
            thresholds.write_bytes(struct.pack("<8H", *([128] * 8)))
            output = b"0\t4\t0,0,200,0,0,0,0,0\t4\t4\n1\t0\t0,0,0,0,0,0,0,0\t0\t0\n"
            with mock.patch.object(replay, "run", return_value=SimpleNamespace(stdout=output)):
                metrics, missed = replay.score_corpus(root / "probe", root / "model", thresholds, corpus)
            self.assertEqual(metrics["recall"]["sql_injection"], 1.0)
            self.assertEqual(metrics["benign_any_fpr"], 0.0)
            self.assertEqual(missed, [False, False])
            corrupt = output.replace(b"\t4\t4\n", b"\t0\t4\n", 1)
            with mock.patch.object(replay, "run", return_value=SimpleNamespace(stdout=corrupt)):
                with self.assertRaisesRegex(ValueError, "flags disagree"):
                    replay.score_corpus(root / "probe", root / "model", thresholds, corpus)

    def test_guardrail_blocks_benign_and_category_recall_regressions(self):
        base = {"benign_any_fpr": 0.01, "recall": {name: 0.9 for name in replay.CATEGORIES}}
        candidate = {"benign_any_fpr": 0.011, "recall": dict(base["recall"])}
        self.assertTrue(replay.within_guardrail(candidate, base))
        candidate["benign_any_fpr"] = 0.013
        self.assertFalse(replay.within_guardrail(candidate, base))
        candidate["benign_any_fpr"] = 0.011
        candidate["recall"]["sql_injection"] = 0.87
        self.assertFalse(replay.within_guardrail(candidate, base))


if __name__ == "__main__":
    unittest.main()
