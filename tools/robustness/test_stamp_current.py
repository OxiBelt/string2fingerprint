"""Current-run provenance checks for the aggregate trend."""

import datetime as dt
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import stamp_current
import test_trend


class StampTest(unittest.TestCase):
    def test_stamps_exact_clean_main_report(self):
        report = test_trend.report("2026-W49")
        env = {"GITHUB_ACTIONS": "true", "GITHUB_REPOSITORY": "OxiBelt/string2fingerprint",
               "GITHUB_REF": "refs/heads/main", "GITHUB_EVENT_NAME": "schedule",
               "GITHUB_RUN_ID": "123", "GITHUB_SHA": "a" * 40}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            raw = json.dumps(report).encode()
            path.write_bytes(raw)
            self.assertTrue(stamp_current.stamp(path, env=env,
                                                 now=dt.datetime(2026, 12, 2, tzinfo=dt.timezone.utc)))
            meta = json.loads(Path(str(path) + ".meta").read_text())
            self.assertEqual(meta["report_sha256"], hashlib.sha256(raw).hexdigest())
            env["GITHUB_SHA"] = "b" * 40
            with self.assertRaisesRegex(ValueError, "source differs"):
                stamp_current.stamp(path, env=env,
                                    now=dt.datetime(2026, 12, 2, tzinfo=dt.timezone.utc))

    def test_manual_historical_week_is_not_stamped(self):
        report = test_trend.report("2026-W48")
        env = {"GITHUB_ACTIONS": "true", "GITHUB_REPOSITORY": "OxiBelt/string2fingerprint",
               "GITHUB_REF": "refs/heads/main", "GITHUB_EVENT_NAME": "workflow_dispatch",
               "GITHUB_RUN_ID": "123", "GITHUB_SHA": "a" * 40}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps(report))
            self.assertFalse(stamp_current.stamp(path, env=env,
                                                  now=dt.datetime(2026, 12, 2, tzinfo=dt.timezone.utc)))
            self.assertFalse(Path(str(path) + ".meta").exists())


if __name__ == "__main__":
    unittest.main()
