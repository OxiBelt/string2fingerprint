"""Tests for the exact-byte isolation audit."""

import unittest

import overlap


class OverlapTest(unittest.TestCase):
    def test_scan_detects_exact_bytes_and_preserves_record_index(self):
        records = iter([(b"other", 0), (b"unique audit marker", 4),
                        (b"unique audit marker extra", 4)])
        count, matches = overlap.scan_records({b"unique audit marker"}, records, "train")
        self.assertEqual(count, 3)
        self.assertEqual(matches, [{"source": "train", "index": 1}])

    def test_audit_rejects_a_week_on_smoke(self):
        with self.assertRaises(ValueError):
            overlap.audit("smoke", "2026-W48")


if __name__ == "__main__":
    unittest.main()
