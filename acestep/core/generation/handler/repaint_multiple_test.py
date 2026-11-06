"""Tests for multi-region conditioning and waveform splicing."""

import unittest

import torch

from acestep.core.generation.handler.conditioning_masks_test import _build, _make_host
from acestep.core.generation.handler.repaint_waveform_splice import apply_repaint_waveform_splice


class MultipleRepaintTests(unittest.TestCase):
    """Ensure unselected audio remains intact between regions."""

    def test_masks_preserve_middle(self):
        chunk, _, _, source, mask = _build(
            _make_host(), repainting_start=[[0.2, 2.0]], repainting_end=[[0.4, 2.2]],
            task_type="repaint",
        )
        self.assertTrue(chunk[0, 5:10].all())
        self.assertTrue(chunk[0, 50:55].all())
        self.assertFalse(chunk[0, 20])
        self.assertFalse(mask[0, 20])
        self.assertTrue(mask[0, 5] and mask[0, 50])
        self.assertEqual(source[0, 5, 0], 0)
        self.assertEqual(source[0, 20, 0], 1)

    def test_splice_keeps_unselected_samples(self):
        result = apply_repaint_waveform_splice(
            torch.ones(1, 1, 100), torch.zeros(1, 1, 100),
            [[1.0, 5.0]], [[2.0, 6.0]], sample_rate=10, crossfade_duration=0,
        )
        self.assertTrue((result[0, 0, 10:20] == 1).all())
        self.assertTrue((result[0, 0, 50:60] == 1).all())
        self.assertTrue((result[0, 0, 20:50] == 0).all())
