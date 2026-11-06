"""Focused regression checks for multiple repaint ranges."""

import unittest
from unittest.mock import patch

import torch

from acestep.core.generation.handler.generate_music_test import _Host
from acestep.core.generation.handler.repaint_regions import parse_repaint_regions
from acestep.core.generation.handler.repaint_waveform_splice import apply_repaint_waveform_splice


class RepaintPublicationTests(unittest.TestCase):
    """Check range defaults, boundaries, waveform preservation and execution count."""

    def test_empty_fields_preserve_existing_default_range(self):
        """Empty fields select the existing start-to-end default, not an empty mask."""
        self.assertEqual(parse_repaint_regions('', ''), [(0.0, -1.0)])

    def test_single_range_parses_as_before(self):
        """A single pair remains supported."""
        self.assertEqual(parse_repaint_regions('1', '2'), [(1.0, 2.0)])

    def test_five_regions_run_through_one_service_call(self):
        """Five ranges reach one generation call together."""
        host = _Host()
        regions = [(0., 0.5), (1., 1.5), (2., 2.5), (3., 3.5), (4.5, 5.)]
        with patch.object(host, '_run_generate_music_service_with_progress',
                          wraps=host._run_generate_music_service_with_progress) as service:
            result = host.generate_music(captions='test', task_type='repaint',
                repainting_start=0., repainting_end=5., repainting_regions=regions,
                repaint_mode='aggressive')
        self.assertTrue(result['success'])
        service.assert_called_once()
        inputs = service.call_args.kwargs['service_inputs']
        self.assertEqual(inputs['repainting_start_batch'], [[a for a, _ in regions]])
        self.assertEqual(inputs['repainting_end_batch'], [[b for _, b in regions]])

    def test_five_regions_and_boundaries_preserve_unselected_samples(self):
        """One union mask includes edge regions and keeps the intervening source."""
        pred, src = torch.ones(1, 1, 100), torch.zeros(1, 1, 100)
        starts, ends = [0, 2, 4, 6, 9], [1, 3, 5, 7, 10]
        result = apply_repaint_waveform_splice(pred, src, [starts], [ends],
                                                sample_rate=10, crossfade_duration=0)
        expected = torch.zeros_like(src)
        for start, end in zip(starts, ends):
            expected[..., start * 10:end * 10] = 1
        torch.testing.assert_close(result, expected)


if __name__ == '__main__':
    unittest.main()
