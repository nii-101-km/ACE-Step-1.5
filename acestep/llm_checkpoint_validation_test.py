"""Regressions for LM shards missing from otherwise discoverable model folders."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from acestep.llm_checkpoint_validation import validate_lm_checkpoint_files
from acestep.llm_inference import LLMHandler


class LMCheckpointValidationTests(unittest.TestCase):
    """Reject incomplete sharded weights before a backend can use random parameters."""

    def setUp(self):
        """Create an isolated checkpoint index without real model weights."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.model = self.directory / "lm-4B"
        self.model.mkdir()
        self.index_path = self.model / "model.safetensors.index.json"
        self.index_path.write_text(json.dumps({"weight_map": {
            "model.embed_tokens.weight": "first.safetensors",
            "model.layers.35.mlp.down_proj.weight": "second.safetensors",
        }}))
        (self.model / "first.safetensors").touch()

    def test_complete_shards_are_accepted(self):
        """A complete sharded checkpoint passes without changing any files."""
        (self.model / "second.safetensors").touch()
        before = self.index_path.read_bytes()
        validate_lm_checkpoint_files(str(self.model))
        self.assertEqual(self.index_path.read_bytes(), before)

    def test_missing_shard_is_named_in_error(self):
        """One existing shard must not hide the absent shard required by the index."""
        with self.assertRaisesRegex(FileNotFoundError, "missing second.safetensors"):
            validate_lm_checkpoint_files(str(self.model))

    def test_unsharded_checkpoint_keeps_backend_validation(self):
        """Existing unsharded 0.6B and 1.7B paths do not acquire extra requirements."""
        validate_lm_checkpoint_files(str(self.directory))

    def test_invalid_index_is_rejected(self):
        """Malformed maps fail explicitly instead of suggesting the model is complete."""
        for index in ({}, [], {"weight_map": {}}, {"weight_map": {"weight": None}}):
            with self.subTest(index=index):
                self.index_path.write_text(json.dumps(index))
                with self.assertRaises(ValueError):
                    validate_lm_checkpoint_files(str(self.model))

    def test_ui_initialization_fails_before_loading_either_backend(self):
        """Both backends report the missing shard without allocating model or tokenizer."""
        for backend in ("vllm", "pt"):
            with self.subTest(backend=backend), patch.dict(os.environ, {}, clear=True), patch(
                "acestep.llm_inference.AutoTokenizer.from_pretrained",
            ) as tokenizer, patch.object(LLMHandler, "_initialize_5hz_lm_vllm") as load_vllm, patch(
                "acestep.llm_inference.AutoModelForCausalLM.from_pretrained",
            ) as load_pt:
                handler = LLMHandler()
                status, success = handler.initialize(
                    str(self.directory), "lm-4B", backend=backend, device="cpu",
                )
            self.assertFalse(success)
            self.assertFalse(handler.llm_initialized)
            self.assertIn("missing second.safetensors", status)
            tokenizer.assert_not_called()
            load_vllm.assert_not_called()
            load_pt.assert_not_called()


if __name__ == "__main__":
    unittest.main()
