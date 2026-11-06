"""Tests for parsing multiple repaint regions."""

import unittest

from acestep.core.generation.handler.repaint_regions import parse_repaint_regions


class RepaintRegionsTests(unittest.TestCase):
    """Verify paired comma-separated inputs and invalid input handling."""

    def test_multiple_pairs(self):
        self.assertEqual(parse_repaint_regions("10,16,40", "12,20,41"),
                         [(10, 12), (16, 20), (40, 41)])

    def test_default_end(self):
        self.assertEqual(parse_repaint_regions("0", "-1"), [(0, -1)])

    def test_invalid_ranges(self):
        for starts, ends in [("1,2", "3"), ("1", "1"), ("nan", "3"), ("1,", "3,4")]:
            with self.subTest(starts=starts, ends=ends), self.assertRaises(ValueError):
                parse_repaint_regions(starts, ends)
