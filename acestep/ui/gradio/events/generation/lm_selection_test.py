"""Regression checks for preserving LM selection and reporting skipped analysis."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from acestep.ui.gradio.events.generation.llm_analysis_actions import analyze_src_audio
from acestep.ui.gradio.events.generation.model_config import update_model_type_settings
from acestep.ui.gradio.i18n import t


class LMSelectionTests(unittest.TestCase):
    """Model changes must preserve the user's independent LM initialization choice."""

    def test_base_selection_preserves_lm_checkbox(self):
        """Both base variants leave an enabled or disabled LM checkbox unchanged."""
        for model in ("acestep-v15-base", "acestep-v15-xl-base"):
            with self.subTest(model=model):
                update = update_model_type_settings(model)[8]
                self.assertNotIn("value", update)

    def test_turbo_selection_preserves_lm_checkbox(self):
        """Turbo's existing LM choice and diffusion defaults remain unchanged."""
        updates = update_model_type_settings("acestep-v15-turbo")
        self.assertNotIn("value", updates[8])
        self.assertEqual(updates[0]["value"], 8)

    @patch("acestep.ui.gradio.events.generation.llm_analysis_actions.gr.Warning")
    @patch("acestep.ui.gradio.events.generation.llm_analysis_actions.understand_music")
    def test_analysis_without_lm_warns_and_preserves_audio_codes(self, understand, warning):
        """A skipped LM analysis gives a translated warning while retaining audio codes."""
        codes = "<|audio_code_123|>"
        dit = SimpleNamespace(model=object(), convert_src_audio_to_codes=MagicMock(
            return_value=codes))
        result = analyze_src_audio(dit, SimpleNamespace(llm_initialized=False), "audio.wav")
        self.assertEqual(len(result), 10)
        self.assertEqual(result[0], codes)
        self.assertEqual(result[1], t("messages.lm_not_initialized"))
        warning.assert_called_once_with(t("messages.lm_not_initialized"))
        understand.assert_not_called()


if __name__ == "__main__":
    unittest.main()
