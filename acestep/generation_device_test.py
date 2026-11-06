"""Generation initialization tests for explicit CUDA indices and environment overrides."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from acestep.core.generation.handler.init_service_memory_basic import InitServiceMemoryBasicMixin
from acestep.core.generation.handler.init_service_orchestrator import InitServiceOrchestratorMixin
from acestep.core.generation.handler.init_service_setup import InitServiceSetupMixin


class _GenerationHost(InitServiceOrchestratorMixin, InitServiceSetupMixin):
    """Minimal host retaining real orchestration with model loaders mocked."""

    def __init__(self):
        """Provide the loader hooks needed for initialization assertions."""
        self.config = SimpleNamespace(_attn_implementation="sdpa")
        self._ensure_models_present = MagicMock(return_value=None)
        self._sync_model_code_if_needed = MagicMock()
        self._load_main_model_from_checkpoint = MagicMock()
        self._load_vae_model = MagicMock(return_value="vae")
        self._load_text_encoder_and_tokenizer = MagicMock(return_value="text")
        self._initialize_mlx_backends = MagicMock(return_value=("Disabled", "Disabled"))
        self._validate_quantization_setup = MagicMock()


class GenerationDeviceTests(unittest.TestCase):
    """Check routing of all generation components and index-aware tensor transfers."""

    def test_generation_loaders_receive_selected_gpu(self):
        """An environment override reaches DiT, VAE, text encoder and saved config."""
        host = _GenerationHost()
        with patch.dict(os.environ, {"ACESTEP_GENERATION_DEVICE": "cuda:1"}, clear=True), patch(
            "torch.cuda.is_available", return_value=True,
        ), patch("torch.cuda.device_count", return_value=2), patch(
            "acestep.gpu_config.is_rocm_available", return_value=False,
        ), patch("acestep.gpu_config.cuda_supports_bfloat16", return_value=True) as capability:
            status, ok = host.initialize_service("/unused", "test-dit", device="cpu")
        self.assertTrue(ok, status)
        self.assertEqual(host.dtype, torch.bfloat16)
        self.assertEqual(host.device, "cuda:1")
        capability.assert_called_once_with(1)
        for loader in (host._load_main_model_from_checkpoint, host._load_vae_model,
                       host._load_text_encoder_and_tokenizer):
            self.assertEqual(loader.call_args.kwargs["device"], "cuda:1")
        self.assertEqual(host.last_init_params["device"], "cuda:1")

    def test_cpu_default_is_unchanged(self):
        """Unconfigured CPU initialization keeps its dtype and model destinations."""
        host = _GenerationHost()
        with patch.dict(os.environ, {}, clear=True):
            status, ok = host.initialize_service("/unused", "test-dit", device="cpu")
        self.assertTrue(ok, status)
        self.assertEqual(host.device, "cpu")
        self.assertEqual(host.dtype, torch.float32)
        self.assertEqual(host._load_vae_model.call_args.kwargs["device"], "cpu")

    def test_unavailable_gpu_prevents_loading(self):
        """An unavailable explicit GPU returns the existing service failure contract."""
        host = _GenerationHost()
        with patch.dict(os.environ, {}, clear=True), patch(
            "torch.cuda.is_available", return_value=False,
        ):
            status, ok = host.initialize_service("/unused", "test-dit", device="cuda:1")
        self.assertFalse(ok)
        self.assertIn("unavailable", status)
        host._load_main_model_from_checkpoint.assert_not_called()

    def test_silence_latent_moves_between_cuda_indices(self):
        """A latent on GPU 0 must transfer when generation changes to GPU 1."""
        host = InitServiceMemoryBasicMixin()
        host.device = "cuda:1"
        host.dtype = torch.bfloat16
        host.silence_latent = MagicMock(device=torch.device("cuda:0"))
        source = host.silence_latent
        host._ensure_silence_latent_on_device()
        source.to.assert_called_once_with("cuda:1")


if __name__ == "__main__":
    unittest.main()
