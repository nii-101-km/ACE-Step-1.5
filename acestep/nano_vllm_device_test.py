"""Focused tests for nano-vLLM GPU selection without optional kernel imports."""

import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from acestep.llm_inference import LLMHandler

_NANO_ROOT = Path(__file__).parent / "third_parts" / "nano-vllm" / "nanovllm"


def _runner_method(name: str):
    """Load an actual runner method without importing CUDA-only kernel modules."""
    tree = ast.parse((_NANO_ROOT / "engine" / "model_runner.py").read_text())
    runner = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    method = next(node for node in runner.body if isinstance(node, ast.FunctionDef) and node.name == name)
    method.returns = None
    for arg in method.args.args:
        arg.annotation = None
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "model_runner.py", "exec"), namespace)
    return namespace[name]


class NanoVLLMDeviceTests(unittest.TestCase):
    """Keep explicit GPU selection separate from tensor-parallel ranks."""

    def test_config_default_and_explicit_gpu(self):
        """The default rank mapping stays intact; explicit indices require one worker."""
        spec = importlib.util.spec_from_file_location("nano_device_config_test", _NANO_ROOT / "config.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: module}):
            spec.loader.exec_module(module)
            with patch.object(module.os.path, "isdir", return_value=True), patch.object(
                module.AutoConfig, "from_pretrained",
                return_value=SimpleNamespace(max_position_embeddings=4096),
            ):
                self.assertIsNone(module.Config("model").device_index)
                self.assertEqual(module.Config("model", device_index=1).device_index, 1)
                with self.assertRaises(ValueError):
                    module.Config("model", device_index=1, tensor_parallel_size=2)

    def test_runner_selects_gpu_independently_of_rank(self):
        """Worker rank 0 loads on GPU 1 when explicitly configured."""
        initialize = _runner_method("__init__")
        config = SimpleNamespace(hf_config=None, kvcache_block_size=256, enforce_eager=True,
                                 tensor_parallel_size=1, device_index=1)
        host = SimpleNamespace()
        with patch("torch.cuda.set_device") as select, patch(
            "torch.cuda.get_device_properties", side_effect=RuntimeError("stop before loading"),
        ) as properties:
            with self.assertRaisesRegex(RuntimeError, "stop before loading"):
                initialize(host, config, 0, [])
        self.assertEqual(host.rank, 0)
        self.assertEqual(host.device_index, 1)
        select.assert_called_once_with(1)
        properties.assert_called_once_with(1)

    def test_worker_call_scopes_gpu_and_restores_after_error(self):
        """Inference in a new thread scopes implicit CUDA allocations to its own GPU."""
        call = _runner_method("call")
        host = SimpleNamespace(world_size=1, rank=0, device_index=1,
                               run=MagicMock(side_effect=RuntimeError("inference failed")))
        with patch("torch.cuda.device") as context:
            with self.assertRaisesRegex(RuntimeError, "inference failed"):
                call(host, "run", "input")
            context.assert_called_once_with(1)
            context.return_value.__exit__.assert_called_once()
        host.run.assert_called_once_with("input")

    def test_llm_constructor_receives_gpu_index(self):
        """LLM initialization passes the selected index through to the bundled engine."""
        handler = LLMHandler()
        handler.device = "cuda:1"
        fake_nano = MagicMock()
        with patch.dict(sys.modules, {
            "nanovllm": fake_nano,
            "nanovllm.config": SimpleNamespace(
                Config=SimpleNamespace(__dataclass_fields__={"device_index": None}),
            ),
        }), patch(
            "torch.cuda.is_available", return_value=True,
        ), patch("torch.cuda.get_device_name", return_value="NVIDIA"), patch(
            "torch.cuda.device",
        ), patch("torch.cuda.empty_cache"), patch.object(
            handler, "_cleanup_torch_distributed_state",
        ), patch.object(handler, "get_gpu_memory_utilization", return_value=(0.3, False)):
            status = handler._initialize_5hz_lm_vllm("/unused", enforce_eager=True)
        self.assertTrue(handler.llm_initialized, status)
        self.assertEqual(fake_nano.LLM.call_args.kwargs["device_index"], 1)
        self.assertEqual(fake_nano.LLM.call_args.kwargs["tensor_parallel_size"], 1)

    def test_stale_package_cannot_silently_ignore_gpu(self):
        """Older installed nano-vLLM must fail before its GPU-0 constructor runs."""
        handler = LLMHandler()
        handler.device = "cuda:1"
        fake_nano = MagicMock()
        with patch.dict(sys.modules, {
            "nanovllm": fake_nano,
            "nanovllm.config": SimpleNamespace(
                Config=SimpleNamespace(__dataclass_fields__={}),
            ),
        }), patch("torch.cuda.is_available", return_value=True):
            status = handler._initialize_5hz_lm_vllm("/unused")
        self.assertFalse(handler.llm_initialized)
        self.assertIn("reinstall-package nano-vllm", status)
        fake_nano.LLM.assert_not_called()


if __name__ == "__main__":
    unittest.main()
