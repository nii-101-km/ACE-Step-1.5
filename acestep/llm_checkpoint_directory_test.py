"""Regressions for shared checkpoint discovery and LLM initialization paths."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from acestep.llm_inference import LLMHandler


class LLMCheckpointDirectoryTests(unittest.TestCase):
    """Use the same shared weights for the model selector and actual loading."""

    def _initialize_until_tokenizer(self, environment: dict[str, str]) -> LLMHandler:
        """Capture the resolved path without loading weights or using a GPU."""
        handler = LLMHandler()
        with patch.dict(os.environ, environment, clear=True), patch(
            "os.path.exists", return_value=True,
        ), patch(
            "acestep.llm_inference.AutoTokenizer.from_pretrained",
            side_effect=RuntimeError("stop before loading weights"),
        ) as tokenizer:
            status, success = handler.initialize(
                "/installation/checkpoints", "acestep-5Hz-lm-1.7B",
                backend="pt", device="cpu",
            )
        self.assertFalse(success)
        self.assertIn("stop before loading weights", status)
        tokenizer.assert_called_once_with(handler._lm_full_model_path, use_fast=True)
        return handler

    def test_shared_directory_overrides_ui_project_directory(self):
        """The UI's default local path must not hide weights found in shared storage."""
        handler = self._initialize_until_tokenizer({"ACESTEP_CHECKPOINTS_DIR": "/shared/models"})
        self.assertEqual(handler._lm_full_model_path, "/shared/models/acestep-5Hz-lm-1.7B")
        self.assertEqual(handler._last_initialize_config["checkpoint_dir"], "/shared/models")

    def test_no_override_preserves_explicit_directory(self):
        """Existing single-installation callers retain their explicit checkpoint path."""
        handler = self._initialize_until_tokenizer({})
        self.assertEqual(handler._lm_full_model_path, "/installation/checkpoints/acestep-5Hz-lm-1.7B")
        self.assertEqual(handler._last_initialize_config["checkpoint_dir"], "/installation/checkpoints")

    def test_shared_directory_expands_home(self):
        """Initialization uses the existing resolver's home expansion semantics."""
        handler = self._initialize_until_tokenizer({"ACESTEP_CHECKPOINTS_DIR": "~/shared-models"})
        expected = str(Path("~/shared-models").expanduser().resolve())
        self.assertEqual(handler._last_initialize_config["checkpoint_dir"], expected)

    def test_empty_override_preserves_explicit_directory(self):
        """An empty optional variable behaves exactly like an unset variable."""
        handler = self._initialize_until_tokenizer({"ACESTEP_CHECKPOINTS_DIR": ""})
        self.assertEqual(handler._last_initialize_config["checkpoint_dir"], "/installation/checkpoints")


if __name__ == "__main__":
    unittest.main()
