import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from documind.api import create_app
from documind.embeddings import HashEmbedder
from documind.store import Store

SAMPLE=Path(__file__).resolve().parents[1]/"sample/os_notes.pdf"
class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.db=Path(self.tmp.name)/"test.db"
        self.store=Store(self.db,HashEmbedder())
        self.client=TestClient(create_app(self.store))
        self.client.__enter__()
    def tearDown(self):
        self.client.__exit__(None,None,None)
        self.tmp.cleanup()
    def upload(self):
        return self.client.post("/api/documents",files={"file":("os.pdf",SAMPLE.read_bytes(),"application/pdf")})
    def test_upload_duplicate_persistence(self):
        d=self.upload().json()
        self.assertFalse(d["duplicate"])
        self.assertTrue(self.upload().json()["duplicate"])
        self.assertEqual(Store(self.db,HashEmbedder()).documents()[0]["id"],d["id"])
        self.assertEqual(len(self.client.get("/api/documents").json()),1)
    def test_retrieval_modes(self):
        self.upload()
        for mode in ["dense","keyword","hybrid"]:
            with self.subTest(mode=mode):
                r=self.client.post("/api/search",json={"question":"mutex exclusive access","k":1,"mode":mode})
                self.assertEqual(r.status_code,200)
                self.assertEqual(r.json()["hits"][0]["page"],1)
    def test_delete(self):
        d=self.upload().json()
        self.assertEqual(self.client.delete("/api/documents/"+str(d["id"])).status_code,200)
        self.assertEqual(self.client.post("/api/search",json={"question":"mutex"}).json()["hits"],[])
        self.assertEqual(self.client.delete("/api/documents/"+str(d["id"])).status_code,404)
    def test_invalid_pdf(self):
        self.assertEqual(self.client.post("/api/documents",files={"file":("bad.pdf",b"not PDF")}).status_code,400)
    def test_document_scope(self):
        self.upload()
        self.assertEqual(self.client.post("/api/search",json={"question":"mutex","document_ids":[999]}).json()["hits"],[])
    def test_invalid_query(self):
        self.assertEqual(self.client.post("/api/search",json={"question":"mutex","k":0}).status_code,422)
    def test_ask_mock(self):
        self.upload()
        with patch.dict("os.environ",{"OPENROUTER_API_KEY":"test","OPENROUTER_MODEL":"test"}), patch("documind.api.generate_answer",return_value="Mutex [7]"):
            r=self.client.post("/api/ask",json={"question":"mutex","k":1})
            self.assertEqual(r.json()["invalid_citations"],[7])
    def test_home(self):
        self.assertIn("DocuMind",self.client.get("/").text)
        self.assertEqual(self.client.get("/api/health").json()["status"],"ok")
    def test_empty_corpus(self):
        self.assertEqual(self.client.post("/api/search",json={"question":"mutex"}).json()["hits"],[])

if __name__=="__main__":
    unittest.main()
