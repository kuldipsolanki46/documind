import unittest
from unittest.mock import patch
import io
import json
import pymupdf as fitz
from documind.rag import Chunk, VectorIndex, split_text, read_pdf, make_messages, invalid_citations, generate_answer

def toy_embed(texts):
    # Deterministic test double, not an actual semantic embedding model.
    return [[1 + s.lower().count("mutex"), 1 + s.lower().count("semaphore")] for s in texts]

class RagTests(unittest.TestCase):
    def test_chunks(self):
        self.assertEqual(split_text("a b c d e f", 3, 1), ["a b c", "c d e", "e f"])
        self.assertEqual(split_text(""), [])
        with self.assertRaises(ValueError):
            split_text("a", 2, 2)

    def test_pdf_pages(self):
        with fitz.open() as doc:
            doc.new_page().insert_text((50, 50), "Mutex")
            doc.new_page().insert_text((50, 50), "Semaphore")
            data = doc.tobytes()
        chunks = read_pdf("notes.pdf", data)
        self.assertEqual([(c.page, c.text) for c in chunks], [(1, "Mutex"), (2, "Semaphore")])

    def test_retrieval(self):
        index = VectorIndex([Chunk("a.pdf", 1, "mutex mutex"), Chunk("b.pdf", 2, "semaphore semaphore")], toy_embed)
        hits = index.search("mutex mutex", 1)
        self.assertEqual(hits[0][0].filename, "a.pdf")
        self.assertAlmostEqual(hits[0][1], 1, places=5)

    def test_empty_index(self):
        with self.assertRaises(ValueError):
            VectorIndex([], toy_embed)

    def test_prompt(self):
        hits = [(Chunk("a.pdf", 3, "Evidence"), 0.5)]
        self.assertIn("[1] a.pdf, page 3", make_messages("Why?", hits)[1]["content"])

    def test_citation_bounds(self):
        self.assertEqual(invalid_citations("A [1] B [3]", 2), [3])

    @patch("documind.rag.urllib.request.urlopen")
    def test_api_response(self, urlopen):
        urlopen.return_value.__enter__.return_value = io.BytesIO(json.dumps(
            {"choices": [{"message": {"content": "Answer [1]"}}]}
        ).encode())
        self.assertEqual(generate_answer("Why?", [], "test-key", "test-model"), "Answer [1]")
        request = urlopen.call_args.args[0]
        self.assertEqual(json.loads(request.data)["model"], "test-model")

if __name__ == "__main__":
    unittest.main()
