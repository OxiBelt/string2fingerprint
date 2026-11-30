"""Tests for the bounded benign candidate search."""

import unittest

import search


class BenignSearchTest(unittest.TestCase):
    def test_margin_skips_disabled_categories(self):
        self.assertIsNone(search.margin([255] * 8, [256] * 8))
        self.assertEqual(search.margin([255, 100] + [0] * 6, [256, 128] + [256] * 6), -28)

    def test_search_is_deterministic_bounded_and_does_not_edit_the_example(self):
        anchor = b'The guide quotes "SELECT x" as printed text.'
        observed = []

        def score_batch(payloads):
            observed.extend(payloads)
            return [([min(len(payload), 255)] + [0] * 7,
                     1 if len(payload) >= 128 else 0) for payload in payloads]

        inputs = [("case", anchor, [len(anchor)] + [0] * 7, 0)]
        first = search.maximize_benign(inputs, [128] + [256] * 7, 128, 17, score_batch)
        second = search.maximize_benign(inputs, [128] + [256] * 7, 128, 17, score_batch)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0]["evaluations"], 128)
        self.assertTrue(all(anchor in payload for payload in observed))
        self.assertTrue(all(len(payload) <= len(anchor) + 512 for payload in observed))
        self.assertNotIn(anchor.decode(), str(first))

    def test_zero_budget_keeps_initial_state(self):
        def forbidden(_):
            raise AssertionError("score_batch must not be called")

        result = search.maximize_benign([("a", b"ordinary", [0] * 8, 0)],
                                        [128] * 8, 0, 17, forbidden)
        self.assertEqual(result[0]["evaluations"], 0)
        self.assertEqual(result[0]["final_flags"], 0)


if __name__ == "__main__":
    unittest.main()
