import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from config import DEFAULT_PERSONAL_CONFIG, ROOT, load_config, provider_catalog, validate_provider_overrides
from providers import models
from providers.local_retrieval import retrieve


class ProviderConfigTests(unittest.TestCase):
    def test_local_stack_does_not_require_cloud_keys(self):
        with patch.dict(os.environ, {
            "ANTHROPIC_API_KEY": "",
            "GEMINI_API_KEY": "",
            "BRAVE_SEARCH_API_KEY": "",
        }, clear=False):
            config = load_config("test", {
                "reasoningProvider": "ollama",
                "editorProvider": "ollama",
                "searchProvider": "none",
                "localDocsEnabled": True,
            })
        self.assertEqual(config.reasoning_provider, "ollama")
        self.assertEqual(config.editor_provider, "ollama")
        self.assertEqual(config.search_provider, "none")
        self.assertTrue(config.local_docs_enabled)

    def test_selected_cloud_provider_requires_its_key(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
                load_config("test", {
                    "reasoningProvider": "ollama",
                    "editorProvider": "ollama",
                    "searchProvider": "gemini",
                })

    def test_unknown_browser_override_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown provider settings"):
            validate_provider_overrides({"apiKey": "must-not-be-accepted"})

    def test_default_personal_config_is_outside_repository(self):
        self.assertFalse(DEFAULT_PERSONAL_CONFIG.is_relative_to(ROOT))

    def test_provider_catalog_never_exposes_keys(self):
        serialized = repr(provider_catalog())
        self.assertNotIn("ANTHROPIC_API_KEY", serialized)
        self.assertNotIn("GEMINI_API_KEY", serialized)
        for name in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            secret = os.environ.get(name, "")
            if secret:
                self.assertNotIn(secret, serialized)


class LocalRetrievalTests(unittest.TestCase):
    def test_retrieves_labelled_local_passage(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "policy.md").write_text(
                "Commercial use is permitted under the current license. Attribution is required."
            )
            config = type("Config", (), {
                "local_docs_enabled": True,
                "knowledge_dir": directory,
                "local_result_limit": 3,
            })()
            rows = retrieve(config, "Does the license permit commercial use?")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["evidence_kind"], "local_document_passage")
        self.assertIn("Commercial use", rows[0]["segment_text"])


class GeminiAdapterTests(unittest.TestCase):
    def test_client_lives_outside_retry_callback(self):
        response = type("Response", (), {
            "text": "CONNECTED",
            "candidates": [type("Candidate", (), {"finish_reason": "STOP"})()],
        })()
        fake_client = type("Client", (), {
            "models": type("Models", (), {"generate_content": lambda self, **kwargs: response})(),
        })()
        config = type("Config", (), {
            "gemini_api_key": "private",
            "gemini_reasoning_model": "gemini-test",
        })()
        with patch("google.genai.Client", return_value=fake_client) as constructor:
            result = models._gemini(config, "system", "user", False, 32)
        constructor.assert_called_once_with(api_key="private")
        self.assertEqual(result.text, "CONNECTED")


if __name__ == "__main__":
    unittest.main()
