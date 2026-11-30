"""Regression tests for the independent standard-library model reference."""
import struct
import unittest
from pathlib import Path

import model_reference as ref

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"


class ModelReferenceTest(unittest.TestCase):
    def test_all_checked_in_models_match_every_golden_vector(self):
        for name in ("compact", "default", "strict", "large"):
            with self.subTest(model=name):
                model = ref.parse_model((MODELS / f"{name}.s2fp").read_bytes())
                golden = (MODELS / f"{name}.golden").read_bytes()
                stride = ref.FINGERPRINT_LEN + ref.CATEGORY_COUNT
                self.assertGreater(len(golden), 0)
                self.assertEqual(len(golden) % stride, 0)
                for offset in range(0, len(golden), stride):
                    row = golden[offset:offset + stride]
                    self.assertEqual(ref.infer(model, row[:ref.FINGERPRINT_LEN]), row[ref.FINGERPRINT_LEN:])

    def test_generate_golden_preserves_feature_rows(self):
        model = ref.parse_model((MODELS / "compact.s2fp").read_bytes())
        golden = (MODELS / "compact.golden").read_bytes()
        stride = ref.FINGERPRINT_LEN + ref.CATEGORY_COUNT
        features = b"".join(golden[i:i + ref.FINGERPRINT_LEN] for i in range(0, len(golden), stride))
        self.assertEqual(ref.generate_golden(model, features), golden)

    def test_rejects_corruption_truncation_and_trailing_bytes(self):
        good = (MODELS / "compact.s2fp").read_bytes()
        bad = bytearray(good)
        bad[20] ^= 1
        for candidate in (bytes(bad), good[:-1], good + b"x"):
            with self.subTest(length=len(candidate)), self.assertRaises(ref.ModelFormatError):
                ref.parse_model(candidate)

    def test_rejects_bad_metadata_even_with_recomputed_checksum(self):
        good = bytearray((MODELS / "compact.s2fp").read_bytes())
        layout_len = good[8]
        good[9:9 + layout_len] = b"x" * layout_len
        good[-4:] = struct.pack("<I", ref._fnv1a(good[:-4]))
        with self.assertRaisesRegex(ref.ModelFormatError, "layout version"):
            ref.parse_model(good)

    def test_rejects_incompatible_dimensions_even_with_valid_checksum(self):
        good = bytearray((MODELS / "compact.s2fp").read_bytes())
        pos = 8
        for _ in range(2):
            pos += 1 + good[pos]
        good[pos:pos + 2] = struct.pack("<H", ref.FINGERPRINT_LEN - 1)
        good[-4:] = struct.pack("<I", ref._fnv1a(good[:-4]))
        with self.assertRaisesRegex(ref.ModelFormatError, "dimensions"):
            ref.parse_model(good)

    def test_rejects_partial_feature_row(self):
        model = ref.parse_model((MODELS / "compact.s2fp").read_bytes())
        with self.assertRaises(ValueError):
            ref.generate_golden(model, b"\0")


if __name__ == "__main__":
    unittest.main()
