"""Tests for the independent synthetic robustness case generator."""

from __future__ import annotations

import base64
import gzip
import unittest
from collections import Counter, defaultdict
from urllib.parse import unquote_to_bytes

from cases import E9_COLLISION_TERMS, MAX_PAYLOAD_BYTES, encode_corpus, generate, metadata


class CasesTests(unittest.TestCase):
    def test_base_and_variant_counts(self) -> None:
        for profile, attack_anchors, benign_anchors, variant_count in (
            ("smoke", 8, 32, 2),
            ("full", 16, 128, 8),
        ):
            with self.subTest(profile=profile):
                cases = generate(profile, 17)
                self.assertEqual(len({case.id for case in cases}), len(cases))
                anchors = {case.id: case for case in cases if case.kind.endswith("_anchor")}
                variants_by_origin: dict[str, list] = defaultdict(list)
                attack_counts: Counter[int] = Counter()
                benign_count = 0
                for case in cases:
                    if case.kind.endswith("_variant"):
                        variants_by_origin[case.origin].append(case)
                        self.assertIn(case.origin, anchors)
                        if case.kind == "attack_variant":
                            self.assertIn(case.family, {
                                "e3_base64", "e3_percent", "e3_gzip", "e4_boundary",
                        "e5_fields", "e9_collision", "synthetic_context",
                            })
                        else:
                            self.assertEqual(case.family, "benign_context")
                    if case.kind.startswith("attack_"):
                        self.assertEqual(case.labels.bit_count(), 1)
                        attack_counts[case.labels.bit_length() - 1] += int(case.kind.endswith("_anchor"))
                    else:
                        self.assertEqual(case.labels, 0)
                        benign_count += int(case.kind == "benign_anchor")

                self.assertEqual(attack_counts, Counter({index: attack_anchors for index in range(8)}))
                self.assertEqual(benign_count, benign_anchors)
                self.assertEqual(len(anchors), 8 * attack_anchors + benign_anchors)
                self.assertEqual(set(variants_by_origin), set(anchors))
                self.assertTrue(all(len(group) == variant_count for group in variants_by_origin.values()))
                self.assertTrue(all(
                    (anchor.kind == "attack_anchor" and anchor.labels.bit_count() == 1)
                    or (anchor.kind == "benign_anchor" and anchor.labels == 0)
                    for anchor in anchors.values()
                ))

    def test_determinism_and_payload_bounds(self) -> None:
        for profile in ("smoke", "full"):
            cases = generate(profile, -2026)
            self.assertEqual(cases, generate(profile, -2026))
            self.assertTrue(all(isinstance(case.payload, bytes) for case in cases))
            self.assertTrue(all(len(case.payload) <= MAX_PAYLOAD_BYTES for case in cases))

    def test_seed_changes_variant_contexts_but_not_anchors(self) -> None:
        first = generate("smoke", 101)
        second = generate("smoke", 102)
        first_anchors = {":".join(case.id.split(":")[2:]): case.payload
                         for case in first if case.kind.endswith("_anchor")}
        second_anchors = {":".join(case.id.split(":")[2:]): case.payload
                          for case in second if case.kind.endswith("_anchor")}
        self.assertEqual(first_anchors, second_anchors)
        first_variants = {":".join(case.id.split(":")[2:]): case.payload
                          for case in first if case.kind.endswith("_variant")}
        second_variants = {":".join(case.id.split(":")[2:]): case.payload
                           for case in second if case.kind.endswith("_variant")}
        self.assertTrue(any(first_variants[key] != second_variants[key] for key in first_variants))

    def test_every_non_encoded_attack_variant_keeps_its_anchor(self) -> None:
        cases = generate("full", 3)
        anchors = {case.id: case for case in cases if case.kind == "attack_anchor"}
        for case in cases:
            if case.kind != "attack_variant" or case.view in ("raw", "split_fields"):
                continue
            self.assertIn(anchors[case.origin].payload, case.payload, case.id)

    def test_e3_encoded_injection_variants_link_to_decoded_anchors(self) -> None:
        cases = generate("full", 3)
        anchors = {case.id: case for case in cases if case.kind == "attack_anchor"}
        raw_cases = [case for case in cases if case.view == "raw"]
        self.assertGreaterEqual(len(raw_cases), 3)
        raw_labels = {case.labels.bit_length() - 1 for case in raw_cases}
        self.assertTrue({2, 3, 4}.issubset(raw_labels))
        for raw_case in raw_cases:
            baseline = anchors[raw_case.origin]
            self.assertEqual(baseline.view, "decoded")
            self.assertEqual(raw_case.kind, "attack_variant")
            self.assertEqual(raw_case.family, {
                2: "e3_base64", 3: "e3_percent", 4: "e3_gzip",
            }[raw_case.labels.bit_length() - 1])
            raw, decoded = raw_case.payload, baseline.payload
            if raw.startswith(b"\x1f\x8b"):
                result = gzip.decompress(raw)
            elif b"%" in raw:
                result = unquote_to_bytes(raw)
            else:
                result = base64.b64decode(raw, validate=True)
            self.assertEqual(result, decoded)

    def test_e4_positions_preserve_full_anchor_at_each_offset(self) -> None:
        offsets = (255, 256, 257, 511, 512, 513, 1025)
        for profile in ("smoke", "full"):
            cases = generate(profile, 29)
            anchors = {case.id: case for case in cases if case.kind.endswith("_anchor")}
            boundary_cases = [case for case in cases if case.view.startswith("boundary_offset_")]
            self.assertEqual(
                {int(case.view.rsplit("_", 1)[1]) for case in boundary_cases}, set(offsets)
            )
            for case in boundary_cases:
                offset = int(case.view.rsplit("_", 1)[1])
                original = anchors[case.origin].payload
                self.assertEqual(case.family, "e4_boundary")
                self.assertIn(case.labels, (1 << 0, 1 << 2))
                self.assertEqual(case.payload[offset : offset + len(original)], original)
                self.assertEqual(case.payload.find(original), offset)
            self.assertEqual(
                {case.labels.bit_length() - 1 for case in boundary_cases}, {0, 2}
            )

    def test_e5_joined_and_split_views_reconstruct_the_attack(self) -> None:
        cases = generate("full", 31)
        query_cases = [case for case in cases if case.view == "whole_query"]
        split_cases = [case for case in cases if case.view == "split_fields"]
        self.assertEqual(len(query_cases), 2)
        self.assertEqual(len(split_cases), 2)
        self.assertTrue(all(case.labels in (1 << 2, 1 << 4) for case in query_cases))
        self.assertTrue(all(case.family == "e5_fields" for case in query_cases + split_cases))
        anchors = {case.id: case for case in cases if case.kind == "attack_anchor"}
        for case in split_cases:
            self.assertIn(case.labels, (1 << 2, 1 << 4))
            first, second = case.payload.split(b"&part2=", 1)
            self.assertEqual(first.removeprefix(b"part1=") + second, anchors[case.origin].payload)

    def test_e9_pair_keeps_attack_and_distinct_collision_terms(self) -> None:
        generated = generate("smoke", 17)
        anchors = {case.id: case for case in generated if case.kind == "attack_anchor"}
        pairs = defaultdict(list)
        for case in generated:
            if case.family == "e9_collision":
                pairs[case.origin].append(case)
                self.assertIn(anchors[case.origin].payload, case.payload)
        self.assertEqual(len(pairs), 2)
        for variants in pairs.values():
            self.assertEqual({case.view for case in variants}, {"collision_left", "collision_right"})
            self.assertIn(E9_COLLISION_TERMS[0], variants[0].payload)
            self.assertIn(E9_COLLISION_TERMS[1], variants[1].payload)
            if variants[0].labels == 1 << 2:
                self.assertTrue(variants[0].payload.endswith(b" /*ggg*/"))
                self.assertTrue(variants[1].payload.endswith(b" /*Gaa*/"))
            else:
                self.assertTrue(variants[0].payload.endswith(b"<!--ggg-->"))
                self.assertTrue(variants[1].payload.endswith(b"<!--Gaa-->"))

    def test_corpus_encoding_round_trip(self) -> None:
        cases = generate("smoke", 51)
        encoded = encode_corpus(cases)
        offset = 0
        decoded: list[tuple[int, bytes]] = []
        for _case in cases:
            length = int.from_bytes(encoded[offset : offset + 4], "little")
            labels = encoded[offset + 4]
            offset += 5
            payload = encoded[offset : offset + length]
            self.assertEqual(len(payload), length)
            offset += length
            decoded.append((labels, payload))
        self.assertEqual(offset, len(encoded))
        self.assertEqual(decoded, [(case.labels, case.payload) for case in cases])

    def test_metadata_omits_payload(self) -> None:
        cases = generate("smoke", 91)
        rows = metadata(cases)
        self.assertEqual(len(rows), len(cases))
        self.assertTrue(all("payload" not in row for row in rows))
        self.assertEqual(
            set(rows[0]), {"id", "family", "kind", "labels", "origin", "view"}
        )
        self.assertEqual([row["id"] for row in rows], [case.id for case in cases])

    def test_invalid_profile_and_seed(self) -> None:
        with self.assertRaises(ValueError):
            generate("large", 1)
        with self.assertRaises(TypeError):
            generate("smoke", "1")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
