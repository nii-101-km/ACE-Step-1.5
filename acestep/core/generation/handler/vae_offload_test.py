"""Regression tests for legacy VAE weight caches during CPU offload."""

import unittest
from unittest.mock import MagicMock

import torch

from acestep.core.generation.handler.init_service_offload_context import (
    InitServiceOffloadContextMixin,
)


class VaeOffloadTest(unittest.TestCase):
    """Exercise offloading with simulated CUDA tensors on a CPU host."""

    def setUp(self) -> None:
        """Build a nested layer with the attributes set by legacy weight_norm."""
        self.host = MagicMock(device="cuda", current_offload_cost=0, offload_to_cpu=True)
        self.host._get_rss_mb.return_value = 0
        self.layer = torch.nn.Module()
        self.layer.weight_g = torch.nn.Parameter(torch.ones(1))
        self.layer.weight_v = torch.nn.Parameter(torch.ones(1))
        self.cached = MagicMock(spec=torch.Tensor, is_cuda=True)
        self.layer.weight = self.cached
        self.host.vae_device = "cuda:1"
        self.host.vae = torch.nn.Sequential(self.layer, torch.nn.Linear(1, 1))
        self.context = InitServiceOffloadContextMixin._load_model_context

    def test_offload(self) -> None:
        """Move only the plain CUDA weight when leaving the VAE context."""
        parameter = self.host.vae[1].weight
        with self.context(self.host, "vae"):
            self.assertIs(self.layer.weight, self.cached)
            self.assertEqual(self.host._recursive_to_device.call_args.args[1], "cuda:1")
        self.assertIs(self.layer.weight, self.cached.detach.return_value.cpu.return_value)
        self.assertIs(self.host.vae[1].weight, parameter)

    def test_failure(self) -> None:
        """Release the cache even when inference fails."""
        with self.assertRaises(torch.OutOfMemoryError):
            with self.context(self.host, "vae"):
                raise torch.OutOfMemoryError()
        self.cached.detach.return_value.cpu.assert_called_once_with()

    def test_cpu_weight(self) -> None:
        """Leave existing CPU weights untouched."""
        self.cached.is_cuda = False
        with self.context(self.host, "vae"):
            pass
        self.cached.detach.assert_not_called()

    def test_disabled(self) -> None:
        """Preserve persistent weights when CPU offload is disabled."""
        self.host.offload_to_cpu = False
        with self.context(self.host, "vae"):
            pass
        self.cached.detach.assert_not_called()
