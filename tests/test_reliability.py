import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import urllib.error
from fastapi.testclient import TestClient
from documind.api import create_app
from documind.embeddings import HashEmbedder
from documind.store import Store
from documind.rag import ModelAPIError, generate_answer

SAMPLE = Path(__file__).resolve().parents[1] / "sample/os_notes.pdf"

class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / "test.db", HashEmbedder())
        self.store.ingest("os.pdf", SAMPLE.read_bytes())
        self.client = TestClient(create_app(self.store))
        self.client.__enter__()
    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.tmp.cleanup()

    def ask(self, env, outcomes):
        with patch.dict("os.environ", env, clear=True), patch(
            "documind.api.generate_answer", side_effect=outcomes
        ) as generate:
            response = self.client.post("/api/ask", json={"question": "mutex", "k": 1})
            self.assertEqual(response.status_code, 200)
            return response.json(), generate

    def test_missing_key_preserves_evidence(self):
        result, call = self.ask({}, [])
        self.assertEqual(result["generation_status"], "unavailable")
        self.assertEqual(len(result["hits"]), 1)
        self.assertIsNone(result["answer"])
        call.assert_not_called()

    def test_transient_failure_uses_fallback(self):
        result, call = self.ask(
            {"OPENROUTER_API_KEY": "test", "OPENROUTER_MODEL": "primary",
             "OPENROUTER_FALLBACK_MODEL": "backup"},
            [ModelAPIError("HTTP 429", True), "Mutex [1]"])
        self.assertEqual(result["generation_status"], "fallback")
        self.assertEqual(result["model_route"], "backup")
        self.assertEqual(result["answer"], "Mutex [1]")
        self.assertEqual(call.call_count, 2)

    def test_both_fail_preserves_evidence(self):
        result, call = self.ask(
            {"OPENROUTER_API_KEY": "test", "OPENROUTER_MODEL": "primary",
             "OPENROUTER_FALLBACK_MODEL": "backup"},
            [ModelAPIError("HTTP 429", True), ModelAPIError("HTTP 503", True)])
        self.assertEqual(result["generation_status"], "unavailable")
        self.assertEqual(len(result["hits"]), 1)
        self.assertEqual(call.call_count, 2)

    def test_nonretryable_failure_does_not_fallback(self):
        result, call = self.ask(
            {"OPENROUTER_API_KEY": "test", "OPENROUTER_MODEL": "primary",
             "OPENROUTER_FALLBACK_MODEL": "backup"},
            [ModelAPIError("HTTP 401", False)])
        self.assertEqual(result["generation_status"], "unavailable")
        self.assertEqual(len(result["hits"]), 1)
        self.assertEqual(call.call_count, 1)

    def test_no_fallback_preserves_evidence(self):
        result, call = self.ask(
            {"OPENROUTER_API_KEY": "test", "OPENROUTER_MODEL": "primary"},
            [ModelAPIError("HTTP 429", True)])
        self.assertEqual(result["generation_status"], "unavailable")
        self.assertEqual(len(result["hits"]), 1)
        self.assertEqual(call.call_count, 1)

    def test_http_error_mapping(self):
        for code, headers, retryable in [(429, {}, True), (401, {}, False),
                                         (429, {"X-Should-Retry": "false"}, False)]:
            with self.subTest(code=code, headers=headers), patch(
                "documind.rag.urllib.request.urlopen",
                side_effect=urllib.error.HTTPError("https://example.com", code, "error", headers, None)
            ):
                with self.assertRaises(ModelAPIError) as ctx:
                    generate_answer("Why?", [], "test-key", "test-model")
                self.assertEqual(ctx.exception.retryable, retryable)
