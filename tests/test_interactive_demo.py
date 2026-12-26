import unittest
from unittest.mock import patch
from pathlib import Path
import pymupdf as fitz
from fastapi.testclient import TestClient
from documind.api import create_app
from documind.sessions import COOKIE, IDLE_SECONDS, MAX_SESSIONS, MAX_UPLOAD
from documind.rag import ModelAPIError, NoRedirect

HEADERS = {"X-DocuMind-Session": "1"}
KEY = "sk-or-v1-testkey1234567890"


def make_pdf(text="unique visitor text zebra", pages=1):
    with fitz.open() as doc:
        for _ in range(pages):
            doc.new_page().insert_text((72, 72), text)
        return doc.tobytes()


class InteractiveDemoTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict("os.environ", {"DOCUMIND_EMBEDDING": "hash",
            "DOCUMIND_DB": "/nonexistent/private.db", "DOCUMIND_COOKIE_SECURE": "1",
            "OPENROUTER_API_KEY": "server-secret", "OPENROUTER_MODEL": "paid-model",
            "OPENROUTER_FALLBACK_MODEL": "paid-backup"})
        env.start()
        self.addCleanup(env.stop)
        self.app = create_app(public_demo=True, interactive_demo=True)
        self.client = TestClient(self.app, base_url="https://testserver")
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.initial = self.client.get("/api/documents")

    def upload(self, data=None, filename="visitor.pdf"):
        return self.client.post("/api/documents",
            content=make_pdf() if data is None else data,
            headers=HEADERS | {"Content-Type": "application/pdf", "X-DocuMind-Filename": filename})

    def ask(self, key=None):
        headers = dict(HEADERS)
        if key:
            headers["X-DocuMind-Key"] = key
        return self.client.post("/api/ask", headers=headers, json={"question": "mutex", "k": 1})

    def test_cookie_and_health(self):
        cookie = self.initial.headers["set-cookie"].lower()
        for flag in ["httponly", "secure", "samesite=strict"]:
            self.assertIn(flag, cookie)
        self.assertEqual(self.client.get("/api/health").json()["interactive_demo"], True)
        self.assertEqual(self.initial.json()[0]["filename"], "os_notes.pdf")
        self.assertEqual(self.initial.headers["cache-control"], "no-store")

    def test_isolation_upload_search_delete(self):
        doc = self.upload()
        self.assertEqual(doc.status_code, 200, doc.text)
        docid = doc.json()["id"]
        # Independent browser cookie jar, same live application.
        other = TestClient(self.app, base_url="https://testserver")
        self.assertEqual(len(other.get("/api/documents").json()), 1)
        self.assertEqual(other.post("/api/search", headers=HEADERS,
            json={"question": "zebra", "mode": "keyword"}).json()["hits"], [])
        self.assertEqual(other.delete(f"/api/documents/{docid}", headers=HEADERS).status_code, 404)
        hits = self.client.post("/api/search", headers=HEADERS,
            json={"question": "zebra", "mode": "keyword"}).json()["hits"]
        self.assertEqual(hits[0]["filename"], "visitor.pdf")
        self.assertEqual(self.client.delete(f"/api/documents/{docid}", headers=HEADERS).status_code, 200)
        self.assertEqual(len(self.client.get("/api/documents").json()), 1)
        self.assertEqual(len(other.get("/api/documents").json()), 1)

    def test_csrf_and_uninitialized_session(self):
        self.assertEqual(self.client.delete("/api/documents/1").status_code, 403)
        other = TestClient(self.app, base_url="https://testserver")
        self.assertEqual(other.post("/api/search", json={"question": "mutex"}, headers=HEADERS).status_code, 409)
        self.assertEqual(len(self.client.get("/api/documents").json()), 1)

    def test_invalid_pdf_and_limits(self):
        self.assertEqual(self.upload(b"not a PDF").status_code, 400)
        self.assertEqual(self.upload(b"%PDF-" + b"x" * MAX_UPLOAD).status_code, 413)
        self.assertEqual(self.upload(make_pdf(pages=31)).status_code, 400)
        self.assertEqual(self.client.post("/api/documents", content=b"hello", headers=HEADERS).status_code, 415)

    def test_document_cap(self):
        for i in range(3):
            result = self.upload(make_pdf(f"document number {i}"), f"{i}.pdf")
            self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(self.upload(make_pdf("extra document")).status_code, 400)
        self.assertEqual(len(self.client.get("/api/documents").json()), 4)

    def test_missing_key_never_uses_server_key(self):
        with patch("documind.api.generate_answer") as call:
            result = self.ask().json()
            self.assertEqual(result["generation_status"], "unavailable")
            self.assertEqual(len(result["hits"]), 1)
            call.assert_not_called()

    def test_key_only_for_this_request_and_free_router(self):
        with patch("documind.api.generate_answer", return_value="Mutex [1]") as call:
            result = self.ask(KEY).json()
            self.assertEqual(result["answer"], "Mutex [1]")
            self.assertEqual(result["model_route"], "openrouter/free")
            self.assertEqual(call.call_args.args[2:], (KEY, "openrouter/free"))
            self.assertTrue(call.call_args.kwargs["public"])
            self.assertNotIn(KEY, str(result))
            self.assertEqual(self.ask().json()["generation_status"], "unavailable")
            self.assertEqual(call.call_count, 1)

    def test_provider_failure_does_not_use_server_fallback(self):
        with patch("documind.api.generate_answer", side_effect=ModelAPIError("HTTP 429", True)) as call:
            result = self.ask(KEY).json()
            self.assertEqual(result["generation_status"], "unavailable")
            self.assertEqual(len(result["hits"]), 1)
            self.assertEqual(call.call_count, 1)

    def test_invalid_key(self):
        with patch("documind.api.generate_answer") as call:
            self.assertEqual(self.ask("random").json()["generation_status"], "unavailable")
            call.assert_not_called()

    def test_expiration_removes_database(self):
        pool = self.app.state.sessions
        token = self.client.cookies.get(COOKIE)
        path = Path(pool.items[token].store.path)
        self.assertTrue(path.exists())
        pool.items[token].last_seen = pool.clock() - IDLE_SECONDS - 1
        result = self.client.post("/api/search", headers=HEADERS, json={"question": "mutex"})
        self.assertEqual(result.status_code, 409)
        self.assertFalse(path.exists())
        self.assertEqual(self.client.get("/api/documents").status_code, 200)
        self.assertNotEqual(self.client.cookies.get(COOKIE), token)

    def test_session_cap(self):
        pool = self.app.state.sessions
        for _ in range(MAX_SESSIONS - 1):
            self.assertIsNotNone(pool.create())
        self.assertIsNone(pool.create())
        other = TestClient(self.app, base_url="https://testserver")
        self.assertEqual(other.get("/api/documents").status_code, 429)

    def test_session_rate_limit(self):
        for _ in range(23):
            self.assertEqual(self.client.get("/api/documents").status_code, 200)
        self.assertEqual(self.client.get("/api/documents").status_code, 429)

    def test_interactive_requires_public_mode(self):
        with self.assertRaises(ValueError):
            create_app(public_demo=False, interactive_demo=True)

    def test_no_provider_redirect(self):
        self.assertIsNone(NoRedirect().redirect_request(None, None, 302, "Moved", {}, "https://other.example"))
