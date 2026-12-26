# DocuMind — Document retrieval and grounded Q&A

A local-first Python learning project that evolves the original Streamlit prototype into a persistent, testable REST application. Upload text-based PDF documents, retrieve supporting page excerpts with keyword or vector search, compare hybrid retrieval, and optionally generate an answer using OpenRouter.

## Quick start (Linux)

Python 3.10–3.12 recommended. No API key, external database or model download is needed for the default lexical baseline.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m uvicorn documind.api:app --host 127.0.0.1 --port 8000
```

Open http://localhost:8000, upload `sample/os_notes.pdf`, click Index document, and search “What is a mutex?”. The Swagger API is at http://localhost:8000/docs. Stop the server with Ctrl+C; indexed documents remain in `data/documind.db`.

The default hash embedding is an offline **lexical baseline**, not a trained semantic model. For the real semantic embedding mode:

```bash
pip install -r requirements-semantic.txt
DOCUMIND_EMBEDDING=semantic DOCUMIND_DB=data/semantic.db \
  python -m uvicorn documind.api:app --host 127.0.0.1 --port 8000
```

This downloads the MiniLM embedding model and installs PyTorch dependencies; allow time and disk space. On an 8 GB laptop use small documents and stop unrelated containers. Re-index documents in the new database: embeddings from different backends are not interchangeable. Backend identity is checked at startup. All document embedding calculations stay local.

### Optional LLM answers

Set the environment variables before starting Uvicorn (use your own key and valid available model ID):

```bash
read -rsp "OpenRouter API key: " OPENROUTER_API_KEY; echo
export OPENROUTER_API_KEY
read -rp "OpenRouter model ID: " OPENROUTER_MODEL
export OPENROUTER_MODEL
```

Use **Ask AI** in the UI. Your question and retrieved text are sent to the provider; do not upload sensitive PDFs. The server never puts the API key in frontend code. Pricing/availability depend on your model. Search keeps working without model access.

## Docker Compose

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f
# Stop (data preserved):
docker compose stop
```

For optional semantic mode, use a separate Compose project and volume to avoid mixing embeddings:

```bash
SEMANTIC=1 DOCUMIND_EMBEDDING=semantic docker compose -p documind-semantic up -d --build
# first stop the default project to free port 8000
docker compose -p documind-semantic stop
```

Do not remove the data volume unless you intend to delete the corpus. The Dockerfile is provided but was not built in the review environment. The GitHub Actions workflow runs tests and the small baseline evaluation after pushing the repository; it has not been run on GitHub yet.

## Architecture

```text
Browser HTML/CSS/JS
  | same-origin JSON + multipart
FastAPI (validation, endpoints)
  | upload + search
Store (transactional document/chunk persistence in SQLite)
  | PDF text extraction -> page-aware chunks -> embeddings
  | FTS5 BM25 ranking + exact cosine retrieval -> reciprocal rank fusion
  | optional top-k excerpts -> OpenRouter -> answer + numbered evidence
```

| File | Purpose |
|---|---|
| documind/rag.py | Existing PDF, chunking, normalization, citation and LLM logic |
| documind/embeddings.py | Offline lexical baseline and optional trained MiniLM embedder |
| documind/store.py | Persistent vectors, FTS5, transactions, search and deletion |
| documind/api.py | FastAPI routes and input validation |
| static/ | Responsive browser UI; no frontend build required |
| tests/ | Original seven tests plus nine API/storage tests |
| evaluate.py | Reproducible retrieval comparison using sample questions |

### REST routes

- GET /api/health — embedding backend and app status
- GET /api/documents — saved corpus metadata
- POST /api/documents — multipart upload, field `file`
- DELETE /api/documents/{id} — delete document and indexes
- POST /api/search — JSON `{"question":"mutex","k":3,"mode":"hybrid"}`
- POST /api/ask — same input, plus model answer if configured
- Optional document_ids array scopes retrieval; absent or empty means all.

## Tests and evaluation

```bash
python -m unittest discover -s tests -v
python evaluate.py --embedding hash
# After installing the semantic requirements:
python evaluate.py --embedding semantic
```

Measured in the development environment: **16 tests passed**, and all 9 sample questions returned the expected page within the first three results in keyword, dense/hash and hybrid modes. Keyword and hybrid Hit@1 = 1.000; hash dense Hit@1 = 0.889. This is a tiny, deliberately simple three-page sample, **not a production performance benchmark**, not evidence that hybrid improves over keyword on real data, and not an evaluation of LLM answers. Semantic retrieval using all-MiniLM-L6-v2 and live OpenRouter question answering were subsequently verified locally. All three retrieval modes achieved Hit@1, Hit@3 and MRR@3 of 1.000 on the nine-question sample.

For interview preparation, add several PDFs and write your own labelled questions first, including paraphrases, ambiguous and unanswerable questions. Report measured results honestly.

## Design decisions and limitations

- SQLite + FTS5 avoids another server on a small laptop. Vectors are normalized float32 blobs; exact cosine scans O(ND), rank sorting O(N log N). FTS5 ranks lexical matches with BM25. RRF sums 1/(60+rank) over candidate lists rather than mixing raw scores. pgvector or ANN indexes could be a later extension, NOT currently implemented.
- SHA-256 detects identical PDF bytes; a duplicate is skipped even under a different filename. Ingestion writes all chunks and lexical rows in one transaction. Deletion removes both indexes. Embedding is computed before the write transaction; duplicate/corpus checks are repeated inside it.
- Local database stores extracted text and vectors, not original PDFs. Page attribution is preserved but scans need OCR (not implemented). Corpus: 10,000 chunks; per PDF: 20 MiB / 2,000 chunks. Word-based chunks may be truncated by the semantic model tokenizer.
- No login, tenancy, public deployment, authentication or background job queue. Run only on localhost; do not expose to the internet. Upload parsing and model CPU/memory limits are demo-level, not hostile-input isolation.
- Top-k ranking does not ensure relevance. Citation checks detect invalid numeric references only, not unsupported claims. Prompt injection and hallucinations are still possible. No claims of guaranteed factuality.
- This adapted learning scaffold was AI-assisted: understand, run, modify and evaluate it yourself before claiming it as a resume project.


Verification note: the frontend JavaScript passed Node syntax checking and the API test confirms the HTML route is served. A full browser smoke test could not be completed because the review environment lacks a working Chromium binary.
