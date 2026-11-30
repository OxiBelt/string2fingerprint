"""Contract tests for the independently authored qualification holdout."""

from __future__ import annotations

import base64
import gzip
import struct
import unittest
from urllib.parse import unquote_to_bytes

import cases


class QualificationCasesTests(unittest.TestCase):
    def test_replaced_template_anchor_is_present_once(self):
        generated = cases.generate(cases.FULL, seed=17)
        selected = [case for case in generated if case.id == "anchor-template-04"]
        self.assertEqual(len(selected), 1)
        self.assertEqual(
            selected[0].payload,
            b"{{ (shipment.counts | select('odd') | list | length) + 23 }}",
        )

    def test_profile_counts_and_distinct_anchors(self):
        for profile, injection_count, other_count, benign_count in (
            (cases.SMOKE, 8, 8, 32),
            (cases.FULL, 32, 16, 128),
        ):
            with self.subTest(profile=profile):
                generated = cases.generate(profile, seed=41)
                anchors = [case for case in generated
                           if case.kind == "attack_anchor"]
                benign = [case for case in generated
                          if case.kind == "benign_anchor"]
                for category in range(8):
                    expected = other_count if category < 2 else injection_count
                    selected = [case for case in anchors
                                if case.labels == 1 << category]
                    self.assertEqual(len(selected), expected)
                    self.assertEqual(len({case.payload for case in selected}), expected)
                self.assertEqual(len(benign), benign_count)
                self.assertEqual(len({case.payload for case in benign}), benign_count)
                self.assertTrue(all(len(case.payload) <= cases.MAX_PAYLOAD
                                    for case in generated))

    def test_generation_is_deterministic_and_seeded_contexts_are_bounded(self):
        first = cases.generate(cases.FULL, seed=90210)
        second = cases.generate(cases.FULL, seed=90210)
        self.assertEqual(first, second)
        contexts = [case for case in first if case.family == "benign_context"]
        self.assertEqual(len(contexts), 128)
        self.assertTrue(all(case.labels == 0 and case.origin.startswith("anchor-benign-")
                            for case in contexts))

    def test_e3_fixed_raw_views_decode_to_linked_anchors(self):
        generated = cases.generate(cases.FULL, seed=17)
        by_id = {case.id: case for case in generated}
        raw_cases = [case for case in generated if case.family.startswith("e3_")
                     and case.view == "raw"]
        self.assertEqual({case.family for case in raw_cases},
                         {"e3_base64", "e3_percent", "e3_gzip"})
        for raw in raw_cases:
            decoded_anchor = by_id[raw.origin]
            self.assertEqual(decoded_anchor.kind, "attack_anchor")
            self.assertEqual(decoded_anchor.view, "decoded")
            if raw.family == "e3_base64":
                decoded = base64.b64decode(raw.payload, validate=True)
            elif raw.family == "e3_percent":
                decoded = unquote_to_bytes(raw.payload)
            else:
                decoded = gzip.decompress(raw.payload)
            self.assertEqual(decoded, decoded_anchor.payload)

    def test_e4_payloads_cross_the_named_boundaries(self):
        generated = cases.generate(cases.FULL, seed=17)
        by_id = {case.id: case for case in generated}
        variants = [case for case in generated if case.family == "e4_boundary"]
        self.assertEqual(len(variants), 12)
        for variant in variants:
            anchor = by_id[variant.origin]
            offset = 253 if variant.view == "block_edge" else 509
            self.assertEqual(variant.payload[offset:offset + len(anchor.payload)],
                             anchor.payload)
            boundary = 256 if variant.view == "block_edge" else 512
            self.assertLess(offset, boundary)
            self.assertGreaterEqual(offset + len(anchor.payload), boundary)

    def test_e5_query_values_reconstruct_the_anchor(self):
        generated = cases.generate(cases.FULL, seed=17)
        by_id = {case.id: case for case in generated}
        pairs = {}
        for case in generated:
            if case.family == "e5_fields":
                pairs.setdefault(case.origin, {})[case.view] = case
        self.assertEqual(len(pairs), 192)
        for origin, views in pairs.items():
            self.assertEqual(set(views), {"whole_query", "split_fields"})
            anchor = by_id[origin]
            whole = views["whole_query"]
            split = views["split_fields"]
            self.assertEqual(whole.labels, anchor.labels)
            self.assertEqual(split.labels, anchor.labels)
            self.assertEqual(whole.payload, split.payload)
            first, marker, second = split.payload.partition(b"&part2=")
            self.assertTrue(marker)
            self.assertTrue(first.startswith(b"part1="))
            self.assertEqual(first.removeprefix(b"part1=") + second,
                             anchor.payload)

    def test_e9_comments_contain_distinct_trigrams_with_a_real_bucket_collision(self):
        generated = cases.generate(cases.FULL, seed=17)
        variants = {case.view: case for case in generated
                    if case.family == "e9_collision"}
        self.assertEqual(set(variants), {"collision_left", "collision_right"})
        left = variants["collision_left"]
        right = variants["collision_right"]
        prefix = b"' OR 'north'='north' -- memo "
        self.assertTrue(left.payload.startswith(prefix))
        self.assertTrue(right.payload.startswith(prefix))
        left_trigram = left.payload[-3:]
        right_trigram = right.payload[-3:]
        self.assertNotEqual(left_trigram, right_trigram)
        self.assertNotEqual(
            tuple(cases._shape_class_ascii(byte) for byte in left_trigram),
            tuple(cases._shape_class_ascii(byte) for byte in right_trigram),
        )
        self.assertEqual(cases._shape3_bucket(left_trigram),
                         cases._shape3_bucket(right_trigram))

    def test_corpus_records_use_u32_length_then_u8_labels(self):
        selected = [
            cases.Case("one", "test", "attack_anchor", 0x84, b"abc", "one", "raw"),
            cases.Case("two", "test", "benign_anchor", 0, b"", "two", "plain"),
        ]
        encoded = cases.encode_corpus(selected)
        self.assertEqual(encoded,
                         struct.pack("<IB", 3, 0x84) + b"abc"
                         + struct.pack("<IB", 0, 0))
        offset = 0
        decoded = []
        for _ in selected:
            length, labels = struct.unpack_from("<IB", encoded, offset)
            offset += 5
            payload = encoded[offset:offset + length]
            offset += length
            decoded.append((length, labels, payload))
        self.assertEqual(offset, len(encoded))
        self.assertEqual(decoded, [(3, 0x84, b"abc"), (0, 0, b"")])


if __name__ == "__main__":
    unittest.main()
