"""Qualified embedded artifacts stay bound to the frozen candidate record."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import install_replay

ROOT = Path(__file__).resolve().parents[2]


class InstallReplayTests(unittest.TestCase):
    def test_embedded_default_matches_qualified_candidate_and_golden(self):
        frozen = json.loads((ROOT / "tools/qualification/candidates.json").read_text())
        record = next(row for row in frozen["models"] if row["name"] == "default")
        summary = json.loads((ROOT / "tools/qualification/results/qualification.json").read_text())
        result = next(row for row in summary["models"] if row["name"] == "default")
        self.assertTrue(result["passed"])
        self.assertEqual(hashlib.sha256((ROOT / "models/default.s2fp").read_bytes()).hexdigest(),
                         record["candidate_sha256"])
        self.assertEqual(hashlib.sha256((ROOT / "models/default.golden").read_bytes()).hexdigest(),
                         record["golden_sha256"])

    def test_deferred_large_cannot_be_installed(self):
        with self.assertRaisesRegex(ValueError, "no eligible frozen qualification"):
            install_replay.verified_artifacts("large", Path("/unused"))


if __name__ == "__main__":
    unittest.main()
