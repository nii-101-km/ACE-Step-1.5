"""Regressions for nested nano-vLLM memory probes on independently assigned GPUs."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from acestep.gpu_config import get_lm_gpu_memory_ratio
from acestep.llm_inference import LLMHandler


class LLMMemoryDeviceTests(unittest.TestCase):
    """Keep KV-cache budgeting on the LM GPU when generation uses another GPU."""

    def test_nested_probes_use_llm_gpu_and_restore_current_gpu(self):
        """Generation's 6 GiB baseline must not inflate the LM GPU's cache budget."""
        gib = 1024**3
        current = [0]
        handler = LLMHandler()
        handler.device = "cuda:1"
        context = MagicMock()

        def enter():
            """Select the LM GPU for current-device probes."""
            current[0] = 1

        def leave(*_args):
            """Restore the generation GPU on context exit."""
            current[0] = 0

        context.__enter__.side_effect = enter
        context.__exit__.side_effect = leave
        with patch.dict(os.environ, {}, clear=True), patch(
            "torch.cuda.device", return_value=context,
        ) as select, patch("torch.cuda.is_available", return_value=True), patch(
            "torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=12*gib),
        ), patch(
            "torch.cuda.mem_get_info",
            side_effect=lambda: (11*gib, 12*gib) if current[0] == 1 else (8*gib, 16*gib),
        ), patch(
            "torch.cuda.memory_allocated", side_effect=lambda: 0 if current[0] == 1 else 6*gib,
        ), patch(
            "acestep.llm_inference.get_lm_gpu_memory_ratio", wraps=get_lm_gpu_memory_ratio,
        ):
            ratio, low_memory = handler.get_gpu_memory_utilization("acestep-5Hz-lm-1.7B")
        self.assertAlmostEqual(ratio, 4.7/12, places=6)
        self.assertFalse(low_memory)
        select.assert_called_once_with(1)
        self.assertEqual(current[0], 0)

    def test_legacy_unindexed_device_does_not_switch_gpu(self):
        """Without explicit selection, existing current-device budgeting stays unchanged."""
        handler = LLMHandler()
        handler.device = "cuda"
        with patch("torch.cuda.device") as select, patch(
            "torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=16*1024**3),
        ), patch("acestep.llm_inference.get_lm_gpu_memory_ratio", return_value=(0.5, 3.4)):
            self.assertEqual(handler.get_gpu_memory_utilization("acestep-5Hz-lm-1.7B"), (0.5, False))
        select.assert_not_called()

    def test_nested_probe_error_restores_cuda_context(self):
        """Budget helper errors release the scoped device before returning fallback values."""
        handler = LLMHandler()
        handler.device = "cuda:1"
        with patch("torch.cuda.device") as context, patch(
            "torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=12*1024**3),
        ), patch("acestep.llm_inference.get_lm_gpu_memory_ratio", side_effect=RuntimeError("probe failed")):
            ratio, low_memory = handler.get_gpu_memory_utilization("acestep-5Hz-lm-1.7B")
        self.assertEqual(ratio, 0.9)
        self.assertFalse(low_memory)
        context.return_value.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
