# DocuMind — Document Intelligence & RAG

A document search and retrieval-augmented generation (RAG) application built with Python and FastAPI. Index text-based PDFs, retrieve relevant page-level excerpts, compare retrieval strategies, and optionally generate evidence-based answers through OpenRouter.

**[Live interactive demo](https://documind-weqm.onrender.com/)** · [Deployment & demo modes](PUBLIC_DEMO.md)

[![CI](https://github.com/kuldipsolanki46/documind/actions/workflows/ci.yaml/badge.svg)](https://github.com/kuldipsolanki46/documind/actions/workflows/ci.yaml)

The live demo runs on Render's free tier using a lightweight lexical embedding baseline. For trained semantic retrieval, run the full application locally. No API key is needed for document search. Hosted AI answers require your own OpenRouter key and depend on provider availability. The free service may take a minute or longer to wake up.

## Features

- PDF text extraction, overlapping page-aware chunks and page-level evidence.
- Keyword retrieval via SQLite FTS5/BM25; exact cosine vector retrieval; hybrid reciprocal rank fusion (RRF).
- Optional local `all-MiniLM-L6-v2` semantic embeddings; offline hash-based lexical baseline for low-resource environments.
- Persistent local corpus, SHA-256 duplicate detection, transactional indexing and deletion.
- OpenRouter integration with numbered source references, optional local model fallback, and retrieval-only degradation if generation is unavailable.
- Interactive public demo with separate temporary document libraries, bounded uploads, session expiry, process-local rate and concurrency limits.
- REST API, browser UI, Docker Compose, 42 automated tests and GitHub Actions CI.

## Try the live demo

1. Open the [live application](https://documind-weqm.onrender.com/).
2. Search the included operating systems sample or upload a non-sensitive text PDF (up to 2 MiB / 30 pages).
3. Ask **What are the four conditions for deadlock?** and inspect the retrieved excerpts.
4. Optionally enter your own OpenRouter API key and select **Ask AI** for an answer with source references. The public app uses the `openrouter/free` route; the key field is cleared after submission and the application does not persist it.

The hosted demo sends the question and retrieved excerpts to OpenRouter only when generation is requested with a key. Do not upload confidential PDFs or use sensitive credentials. Provider quotas and availability are outside the application's control.

## Architecture

```mermaid
flowchart TD
    UI["Browser UI"] --> API["FastAPI REST API"]
    API --> Session["Local store or isolated demo session"]
    Session --> PDF["PDF extraction"]
    PDF --> Chunk["Page-aware overlapping chunks"]
    Chunk --> Embed["Hash baseline or MiniLM embeddings"]
    Chunk --> DB["SQLite document / chunk store"]
    Embed --> DB
    API --> Retrieve["Retrieval service"]
    DB --> BM25["FTS5 / BM25"]
    DB --> Cosine["Exact cosine similarity"]
    BM25 --> RRF["Reciprocal rank fusion"]
    Cosine --> RRF
    Retrieve --> RRF
    BM25 --> Evidence["Ranked excerpts + page references"]
    Cosine --> Evidence
    RRF --> Evidence
    Evidence --> UI
    Evidence --> LLM["Optional OpenRouter generation"]
    LLM --> UI
```

The public interactive mode uses an isolated temporary SQLite database per browser session instead of the configured local corpus. A resource-limited Linux subprocess handles public PDF extraction. The local application uses its persistent database.

### Retrieval and generation

| Stage | Implementation |
|---|---|
| Extraction | PyMuPDF, page numbers retained |
| Chunking | 180 words, 40-word overlap, never crosses a page |
| Embeddings | Normalized float32 vectors; hash-v1-384 or MiniLM |
| Sparse retrieval | SQLite FTS5 with BM25 |
| Dense retrieval | Exact cosine similarity against stored vectors |
| Hybrid retrieval | RRF, using rank contributions of 1/(60 + rank) |
| Generation | Top-k excerpts supplied to OpenRouter with instructions to cite evidence |
| Failure handling | Return retrieved evidence if model generation is unavailable; one optional fallback in local mode |

Hash vectors are **not trained semantic embeddings**. Their dense retrieval scores measure hashed lexical overlap, not semantic confidence. Citation validation checks numeric reference bounds; it does not prove factual accuracy.

## Tech stack

| Area | Technologies |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| Document processing | PyMuPDF |
| Retrieval | NumPy, SQLite FTS5, BM25, cosine similarity, RRF |
| Semantic embeddings | Sentence Transformers, all-MiniLM-L6-v2 |
| LLM integration | OpenRouter chat completions API |
| Frontend | HTML, CSS, JavaScript |
| DevOps | Docker, Docker Compose, GitHub Actions, Render |
| Testing | unittest, FastAPI TestClient, mocked provider responses |

## Run locally

Python 3.10–3.12 on Linux is recommended. Clone the repository and create a virtual environment:

```bash
git clone https://github.com/kuldipsolanki46/documind.git
cd documind
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m uvicorn documind.api:app --host 127.0.0.1 --port 8000
```

Open [localhost:8000](http://localhost:8000). Upload `sample/os_notes.pdf`, index it, then search or ask a question. API documentation is available at [localhost:8000/docs](http://localhost:8000/docs). The default database is `data/documind.db`; indexed documents survive normal local restarts.

### Enable trained semantic embeddings

Stop the current server (Ctrl+C), install the optional requirements and use a separate database:

```bash
pip install -r requirements-semantic.txt
DOCUMIND_EMBEDDING=semantic DOCUMIND_DB=data/semantic.db \
python -m uvicorn documind.api:app --host 127.0.0.1 --port 8000
```

The first run downloads MiniLM and requires additional RAM/disk for the model and dependencies. Re-index PDFs in this database. Do not mix embeddings from different backends.

### Enable local AI answers

Set the environment variables before starting the server. Choose an available model ID.

```bash
read -rsp "OpenRouter API key: " OPENROUTER_API_KEY; echo
export OPENROUTER_API_KEY
export OPENROUTER_MODEL="openrouter/free"
# Optional: set OPENROUTER_FALLBACK_MODEL to a different available model.
```

Restart Uvicorn using either embedding mode. Click **Ask AI**. If no key or model is configured, retrieval still works. Keep keys out of Git and shell history. Never send confidential documents or questions to external models.

### Docker

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f
# Stop, preserving the local data volume:
docker compose stop
```

To run semantic mode in Docker, stop the default project first, then use a distinct Compose project and volume:

```bash
SEMANTIC=1 DOCUMIND_EMBEDDING=semantic \
docker compose -p documind-semantic up -d --build
```

Compose binds to loopback by default. Do not expose the unauthenticated local application publicly or delete the volume unless you intend to remove the corpus.

## Deployment modes

| Capability | Local | Hosted interactive | Hosted read-only |
|---|---|---|---|
| Document storage | Persistent SQLite | Temporary per-session SQLite | Temporary sample corpus |
| Upload / deletion | Yes | Own session only | Disabled |
| Retrieval | Hash or MiniLM | Hash baseline on Render | Hash baseline by default |
| AI | Configured key and model; optional fallback | Visitor key; free router | Disabled |
| API docs | Enabled | Disabled | Disabled |

The live Render service uses the Dockerfile, one worker, and:

```text
DOCUMIND_PUBLIC_DEMO=1
DOCUMIND_PUBLIC_INTERACTIVE=1
DOCUMIND_COOKIE_SECURE=1
DOCUMIND_EMBEDDING=hash
SEMANTIC=0
PORT=8000
```

No server LLM key is needed or used in interactive mode. Set `DOCUMIND_PUBLIC_INTERACTIVE=0` to return to the read-only demo. [PUBLIC_DEMO.md](PUBLIC_DEMO.md) documents the public protocol, local testing commands, limits and threat model.

## API overview

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Status, embedding backend and demo mode |
| GET | `/api/documents` | Document metadata; initializes interactive session |
| POST | `/api/documents` | Index uploaded PDF |
| DELETE | `/api/documents/{id}` | Delete a document and associated index rows |
| POST | `/api/search` | Ranked excerpts and scores |
| POST | `/api/ask` | Optional generated answer, evidence and generation status |

Local uploads use multipart field `file`. Interactive public uploads use raw `application/pdf` with optional percent-encoded `X-DocuMind-Filename`; retain the session cookie and send `X-DocuMind-Session: 1` for mutations and queries. Optional visitor keys are provided only for Ask requests via `X-DocuMind-Key`.

Example local search:

```bash
curl -X POST http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the four conditions for deadlock?","k":3,"mode":"hybrid"}'
```

Supported modes are `keyword`, `dense` and `hybrid`. An optional `document_ids` array restricts the search to selected documents.

## Tests and retrieval evaluation

```bash
python -m unittest discover -s tests -v
python evaluate.py --embedding hash
# With semantic dependencies installed:
python evaluate.py --embedding semantic
```

**42/42 automated tests passed locally**, including API validation, PDF ingestion, retrieval modes, duplicate detection, delete, provider error/fallback handling, session isolation, upload limits, session expiry and prevention of server-key usage in the interactive demo. LLM behavior is tested with mocks; live AI generation has also been manually demonstrated on Render. The CI workflow runs the tests and hash evaluation on pushes and pull requests.

Measured local retrieval results on the bundled three-page sample:

| Embedding | Retrieval | Hit@1 | Hit@3 | MRR@3 |
|---|---|---:|---:|---:|
| Hash | Keyword | 1.000 | 1.000 | 1.000 |
| Hash | Dense | 0.889 | 1.000 | 0.944 |
| Hash | Hybrid | 1.000 | 1.000 | 1.000 |
| MiniLM | Keyword | 1.000 | 1.000 | 1.000 |
| MiniLM | Dense | 1.000 | 1.000 | 1.000 |
| MiniLM | Hybrid | 1.000 | 1.000 | 1.000 |

These results cover **only nine questions on one three-page sample**. They are a reproducible sanity check, not a general benchmark, not evidence that hybrid search is superior on larger corpora, and not a measure of answer accuracy.

## Repository structure

```text
documind/
  api.py              # REST API, demo modes, request limits
  embeddings.py       # Hash and semantic embedding implementations
  rag.py              # Extraction, chunking, prompt and model API
  store.py            # SQLite, FTS5 and vector retrieval
  sessions.py         # Temporary public session libraries
  public_pdf.py       # Resource-limited public extraction worker
static/               # Browser UI and restricted answer formatting
sample/               # Bundled sample PDF
tests/                # Unit and API integration tests
evaluate.py           # Small reproducible retrieval evaluation
Dockerfile
compose.yaml
.github/workflows/ci.yaml
PUBLIC_DEMO.md
```

## Design decisions and limitations

- SQLite avoids an additional database service. Ingestion and deletion maintain both the document/chunk tables and lexical index transactionally. Exact vector retrieval scans O(ND) values; pgvector and approximate nearest-neighbor indexes are not implemented.
- SHA-256 detects identical PDF bytes; original PDF bytes are not retained in the local index. Text and vectors are stored with page attribution. OCR for image-only scans is not implemented.
- Interactive mode limits uploads to 2 MiB and 30 pages, four PDFs including the starter sample per session, 250 chunks per session, and sixteen concurrent visitor sessions. Idle sessions expire after twenty minutes. Hosted libraries are ephemeral.
- Anonymous cookie-based session isolation is not a full authentication or authorization system. The extraction subprocess is resource-limited, not a security sandbox. Rate limits are per-process and not production-grade abuse prevention. Use only non-sensitive documents.
- Model generation can be rate-limited or unavailable, and may hallucinate despite citations. Local fallback is bounded; the public interactive mode uses the visitor's key and does not use server credentials.
- Render free-tier cold starts and resource constraints apply. The hosted lexical retrieval baseline is intentionally lighter than the full local semantic pipeline.

This is an AI-assisted learning project intended for studying information retrieval, backend APIs, deployment and RAG system trade-offs.
