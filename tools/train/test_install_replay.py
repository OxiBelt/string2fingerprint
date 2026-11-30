"""Qualified embedded artifacts stay bound to the frozen candidate record."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import install_replay

ROOT = Path(__file__).resolve().parents[2]


class InstallReplayTests(unittest.TestCase):
    def test_embedded_models_match_qualified_candidates_and_golden(self):
        frozen = json.loads((ROOT / "tools/qualification/candidates.json").read_text())
        summary = json.loads((ROOT / "tools/qualification/results/qualification.json").read_text())
        for name in ("default", "compact"):
            with self.subTest(name=name):
                record = next(row for row in frozen["models"] if row["name"] == name)
                result = next(row for row in summary["models"] if row["name"] == name)
                self.assertTrue(result["passed"])
                self.assertEqual(hashlib.sha256((ROOT / "models" / f"{name}.s2fp").read_bytes()).hexdigest(),
                                 record["candidate_sha256"])
                self.assertEqual(hashlib.sha256((ROOT / "models" / f"{name}.golden").read_bytes()).hexdigest(),
                                 record["golden_sha256"])

    def test_deferred_large_cannot_be_installed(self):
        with self.assertRaisesRegex(ValueError, "no eligible frozen qualification"):
            install_replay.verified_artifacts("large", Path("/unused"))


if __name__ == "__main__":
    unittest.main()
