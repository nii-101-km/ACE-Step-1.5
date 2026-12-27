"""Tests for independent VAE placement and Gradio device selection."""

import unittest
from unittest.mock import MagicMock, patch

import gradio as gr

from acestep.ui.gradio.interfaces.generation_service_config_rows import build_model_device_controls
from acestep.vae_device import resolve_vae_device, vae_device_choices


class VaeDeviceTests(unittest.TestCase):
    """Check device selection without requiring a physical GPU."""

    def test_auto_and_cpu(self):
        """Keep Auto on the main device and allow CPU even without CUDA."""
        with patch("torch.cuda.device_count", return_value=0):
            self.assertEqual(resolve_vae_device("auto", "mps"), "mps")
            self.assertEqual(resolve_vae_device("cpu", "cuda:0"), "cpu")
            self.assertEqual(vae_device_choices(), [("Auto", "auto"), ("CPU", "cpu")])

    def test_missing_gpu(self):
        """Reject an invalid index instead of consuming memory on the main device."""
        with patch("torch.cuda.device_count", return_value=1):
            with self.assertRaises(ValueError):
                resolve_vae_device("cuda:1", "cuda:0")

    def test_gradio_selection(self):
        """Show model names and restore a valid selection by local CUDA index."""
        handler = MagicMock()
        handler.get_available_acestep_v15_models.return_value = ["acestep-v15-turbo"]
        with patch("torch.cuda.device_count", return_value=2), patch(
            "torch.cuda.get_device_name", side_effect=["First", "Second"]
        ), gr.Blocks(analytics_enabled=False):
            controls = build_model_device_controls(handler, True, {"vae_device": "cuda:1"})
            field = controls["vae_device"]
            self.assertEqual(field.value, "cuda:1")
            self.assertIn(("cuda:1 · Second", "cuda:1"), field.choices)
            self.assertEqual(resolve_vae_device(field.value, "cuda:0"), "cuda:1")
