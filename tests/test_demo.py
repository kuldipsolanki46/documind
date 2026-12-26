import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from documind.api import create_app

class PublicDemoTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict("os.environ", {"DOCUMIND_EMBEDDING": "hash",
            "DOCUMIND_DB": "/nonexistent/private.db",
            "OPENROUTER_API_KEY": "secret", "OPENROUTER_MODEL": "test"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client = self.enterContext(TestClient(create_app(public_demo=True))) if hasattr(self, "enterContext") else TestClient(create_app(public_demo=True))
        if not hasattr(self, "enterContext"):
            self.client.__enter__()
            self.addCleanup(self.client.__exit__, None, None, None)

    def test_isolated_sample(self):
        result = self.client.get("/api/health").json()
        self.assertTrue(result["public_demo"])
        self.assertFalse(result["ai_enabled"])
        docs = self.client.get("/api/documents").json()
        self.assertEqual([d["filename"] for d in docs], ["os_notes.pdf"])

    def test_read_only(self):
        self.assertEqual(self.client.post("/api/documents").status_code, 403)
        self.assertEqual(self.client.delete("/api/documents/1").status_code, 403)
        self.assertEqual(self.client.get("/api/documents").json()[0]["filename"], "os_notes.pdf")

    def test_query_and_no_external_generation(self):
        with patch("documind.api.generate_answer") as call:
            result = self.client.post("/api/ask", json={"question":"mutex","k":1}).json()
            self.assertEqual(result["generation_status"], "unavailable")
            self.assertEqual(result["hits"][0]["page"], 1)
            call.assert_not_called()

    def test_request_size(self):
        result = self.client.post("/api/search", content=b"x"*17000)
        self.assertEqual(result.status_code, 413)

    def test_global_query_limit(self):
        for _ in range(60):
            self.assertEqual(self.client.post("/api/search", json={"question":"mutex"}).status_code, 200)
        self.assertEqual(self.client.post("/api/search", json={"question":"mutex"}).status_code, 429)

    def test_headers_and_docs(self):
        response = self.client.get("/")
        self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])
        self.assertEqual(self.client.get("/docs").status_code, 404)
        self.assertEqual(self.client.get("/format.js").status_code, 200)
