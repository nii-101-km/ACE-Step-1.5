"""Regression tests for independently selected generation and language-model GPUs."""

import os
import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import torch

from acestep.component_devices import component_device, cuda_device_context, is_same_device
from acestep.core.generation.handler.init_service_setup import InitServiceSetupMixin
from acestep.llm_inference import LLMHandler


class ComponentDeviceTests(unittest.TestCase):
    """Keep default devices stable and reject unavailable explicit GPUs."""

    def test_default_and_empty_override_preserve_request(self):
        """Single-device and non-CUDA callers retain their existing selection."""
        with patch.dict(os.environ, {}, clear=True):
            for device in ("auto", "cuda", "cpu", "mps", "xpu"):
                self.assertEqual(component_device("lm", device), device)
                self.assertEqual(component_device("generation", device), device)
        with patch.dict(os.environ, {"ACESTEP_LM_DEVICE": " "}, clear=True):
            self.assertEqual(component_device("lm", "cpu"), "cpu")

    def test_separate_overrides(self):
        """Generation and LLM use independently selected visible CUDA indices."""
        with patch.dict(os.environ, {
            "ACESTEP_GENERATION_DEVICE": "cuda:1", "ACESTEP_LM_DEVICE": "cuda:0",
        }, clear=True), patch("torch.cuda.is_available", return_value=True), patch(
            "torch.cuda.device_count", return_value=2,
        ):
            self.assertEqual(InitServiceSetupMixin()._resolve_initialize_device("auto"), "cuda:1")
            self.assertEqual(component_device("lm", "auto"), "cuda:0")

    def test_unavailable_gpu_fails_without_fallback(self):
        """A typo or hidden GPU must not silently put both models on the same GPU."""
        with patch.dict(os.environ, {}, clear=True), patch(
            "torch.cuda.is_available", return_value=True,
        ), patch("torch.cuda.device_count", return_value=1):
            with self.assertRaises(ValueError):
                component_device("lm", "cuda:1")
        with patch.dict(os.environ, {}, clear=True), patch(
            "torch.cuda.is_available", return_value=False,
        ):
            with self.assertRaises(ValueError):
                component_device("generation", "cuda:0")

    def test_device_comparison_includes_index(self):
        """Explicit GPU indices differ; backend aliases and CPU stay compatible."""
        self.assertFalse(is_same_device(torch.device("cuda:0"), "cuda:1"))
        self.assertTrue(is_same_device(torch.device("cuda:1"), "cuda:1"))
        self.assertTrue(is_same_device(torch.device("cuda:0"), "cuda"))
        self.assertTrue(is_same_device(torch.device("cpu"), "cpu"))
        self.assertTrue(is_same_device(torch.device("cpu"), "cpu:0"))
        self.assertTrue(is_same_device(torch.device("xpu:0"), "xpu:1"))

    def test_context_only_selects_explicit_cuda(self):
        """Legacy backend aliases do not add device switching."""
        with patch("torch.cuda.device") as context:
            with cuda_device_context("cpu"):
                pass
            with cuda_device_context("cuda"):
                pass
            context.assert_not_called()
            with cuda_device_context("cuda:1"):
                pass
            context.assert_called_once_with(1)
            context.return_value.__exit__.assert_called_once()


class LLMDeviceTests(unittest.TestCase):
    """Verify CUDA placement, memory queries, and offload with mocked models."""

    def test_unload_cleans_selected_gpu(self):
        """Unloading uses the saved target GPU without affecting the caller's device."""
        handler = LLMHandler()
        handler.device = "cuda:1"
        with patch("torch.cuda.is_available", return_value=True), patch(
            "torch.cuda.device",
        ) as context, patch("torch.cuda.empty_cache") as empty, patch(
            "torch.cuda.synchronize",
        ) as sync:
            handler.unload()
        context.assert_called_once_with(1)
        empty.assert_called_once()
        sync.assert_called_once()

    def test_initialize_places_pytorch_model_on_selected_gpu(self):
        """The shared LLM entrypoint overrides a CPU request for UI/CLI callers."""
        handler = LLMHandler()
        model = MagicMock()
        model.to.return_value = model
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {"ACESTEP_LM_DEVICE": "cuda:1"}, clear=True))
            stack.enter_context(patch("torch.cuda.is_available", return_value=True))
            stack.enter_context(patch("torch.cuda.device_count", return_value=2))
            stack.enter_context(patch("torch.cuda.device"))
            stack.enter_context(patch("torch.cuda.empty_cache"))
            stack.enter_context(patch("torch.cuda.synchronize"))
            stack.enter_context(patch("torch.cuda.get_device_name", return_value="NVIDIA"))
            stack.enter_context(patch("os.path.exists", return_value=True))
            stack.enter_context(patch("acestep.llm_inference.AutoTokenizer"))
            stack.enter_context(patch("acestep.llm_inference.MetadataConstrainedLogitsProcessor"))
            stack.enter_context(patch("acestep.llm_inference.get_global_gpu_config"))
            stack.enter_context(patch(
                "acestep.llm_inference.AutoModelForCausalLM.from_pretrained", return_value=model,
            ))
            status, ok = handler.initialize("/unused", "test-lm", backend="pt", device="cpu")
        self.assertTrue(ok, status)
        self.assertEqual(handler.device, "cuda:1")
        self.assertEqual(handler.dtype, torch.bfloat16)
        model.to.assert_any_call("cuda:1")
        self.assertEqual(handler._last_initialize_config["device"], "cuda:1")

    def test_memory_budget_uses_llm_gpu(self):
        """Memory budgeting reads the LLM device instead of hardcoded GPU 0."""
        handler = LLMHandler()
        handler.device = "cuda:1"
        with patch("torch.cuda.device"), patch("torch.cuda.get_device_properties") as properties, patch(
            "acestep.llm_inference.get_lm_gpu_memory_ratio", return_value=(0.3, 3),
        ):
            properties.return_value.total_memory = 16 * 1024**3
            self.assertEqual(handler.get_gpu_memory_utilization("lm"), (0.3, False))
        properties.assert_called_once_with(torch.device("cuda:1"))

    def test_offload_moves_model_from_wrong_cuda_index(self):
        """The reentrancy guard cannot accept another GPU as the target GPU."""
        handler = LLMHandler()
        handler.device = "cuda:1"
        handler.llm_backend = "pt"
        handler.offload_to_cpu = True
        handler.llm = MagicMock()
        handler.llm.to.return_value = handler.llm
        handler.llm.parameters.return_value = iter([
            MagicMock(device=torch.device("cuda:0")),
        ])
        with patch.object(handler, "_clear_accelerator_cache"), patch(
            "torch.cuda.is_available", return_value=False,
        ):
            with handler._load_model_context():
                handler.llm.to.assert_any_call("cuda:1")
        handler.llm.to.assert_any_call("cpu")


if __name__ == "__main__":
    unittest.main()
