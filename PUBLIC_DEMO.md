# Public demonstration modes

Local mode (default) retains your own document library and optional OpenRouter generation. It is unauthenticated and must stay on localhost.

The default public mode is a separate read-only demonstration: an isolated temporary database seeded exclusively with the included sample PDF, no uploads/deletion, no external LLM generation even if credentials are configured, and a per-process global cap of 60 queries per rolling minute. Queries must have a Content-Length of at most 16 KiB. This is intentionally not a multi-user production deployment or a distributed rate limiter.

## Try locally

```bash
DOCUMIND_PUBLIC_DEMO=1 DOCUMIND_EMBEDDING=hash \
  python -m uvicorn documind.api:app --host 127.0.0.1 --port 8000
```

The sample library is seeded automatically; the configured private database is never opened. The default hash backend is a lexical baseline, not trained semantic retrieval. For real embeddings use DOCUMIND_EMBEDDING=semantic after installing the semantic requirements. A public host needs enough RAM and disk for the model when using semantic mode.

## Docker

```bash
DOCUMIND_PUBLIC_DEMO=1 docker compose up -d --build
```

Compose binds localhost for local testing. On an external cloud platform, use Dockerfile and set DOCUMIND_PUBLIC_DEMO=1; do not configure or expose keys or mount private database volumes. Use a single worker for the process-local query cap. Use a hosting gateway's own abuse protection and quotas as well. An attacker may still exhaust the shared demo quota; this is not robust production-grade DoS protection. If public demo is not enabled, do not expose the application to the internet.

## Reliability

Set OPENROUTER_MODEL and optionally OPENROUTER_FALLBACK_MODEL in local mode. A transient upstream error can trigger at most one alternative model attempt. Permanent errors do not trigger fallback. If generation is unavailable, the response explicitly identifies the degraded state and preserves retrieved excerpts. Read-only public mode never calls the provider. Interactive public mode only calls the provider using a visitor-supplied key; see below.

## Answer rendering

The frontend parses a restricted answer format (bold, inline code, bullet and numbered lists) into DOM elements using text nodes. It does not parse raw HTML or arbitrary Markdown hyperlinks.

## Optional interactive public demonstration (v2.2)

The read-only deployment remains the default whenever public mode is enabled.
Set both switches to enable temporary visitor libraries, upload, delete and optional AI:

| Variable | Value on Render |
| --- | --- |
| DOCUMIND_PUBLIC_DEMO | 1 |
| DOCUMIND_PUBLIC_INTERACTIVE | 1 |
| DOCUMIND_COOKIE_SECURE | 1 (default, HTTPS only) |
| DOCUMIND_EMBEDDING | hash |
| PORT | 8000 |
| SEMANTIC | 0 |

Do not configure a server OpenRouter key on a public host. Interactive mode never
uses a configured server key or fallback model. The visitor supplies their own
OpenRouter key only for an Ask AI request, via a dedicated request header.
The key field is cleared after submission, no key is saved to SQLite or browser
storage by this code, and no redirects are followed when calling the fixed
OpenRouter endpoint. The model route is fixed to `openrouter/free`. Free model
availability and provider limits are external; errors preserve retrieved evidence.
The hosting operator and OpenRouter necessarily receive the request; this is
not a guarantee about third-party logging or privacy. Use non-sensitive sample
documents and a revocable, limited key. Never enter a key over public plain HTTP.

For local testing only (HTTP on loopback):

```bash
DOCUMIND_PUBLIC_DEMO=1 DOCUMIND_PUBLIC_INTERACTIVE=1 \
DOCUMIND_COOKIE_SECURE=0 DOCUMIND_EMBEDDING=hash \
python -m uvicorn documind.api:app --host 127.0.0.1 --port 8000
```

For Docker Compose on localhost, set the same flags and use
`docker compose up -d --build`. The Docker build remains unchanged.

- A random, HttpOnly, SameSite=Strict cookie identifies each temporary SQLite
  library. HTTPS cookies are Secure by default. Mutations require a custom
  request header; the application does not enable CORS. Each visitor initially
  gets the bundled sample, and can delete their own documents only.
- At most 16 simultaneous sessions, four PDFs per session including the sample,
  2 MiB and 30 pages per upload, 120 chunks per new PDF, 250 chunks per session,
  and ten excerpts per query. Idle libraries expire after 20 minutes, with
  periodic cleanup every 30 seconds. Server restart destroys the temporary
  libraries in ordinary shutdown; on Render local storage is ephemeral.
- Raw PDF upload avoids multipart buffering in this mode. Linux PDF parsing
  runs in a separate worker with bounded memory address space, CPU time, text
  and wall time. This protects common resource exhaustion cases, but the worker
  is **not a sandbox**. A hostile file or native parser bug may still cause harm.
- Process-local global and session rate/concurrency limits constrain operations.
  A visitor may exhaust shared quotas; these are not distributed abuse controls.
  Use a single worker and a host-level gateway with its own request/body/time
  limits. This is an anonymous demonstration, not a production document
  service. Do not make it available for sensitive files. Actual peak memory on
  the 512 MB Render tier depends on traffic and documents and must be observed.
- The demo uses lexical hashing plus BM25, not trained semantic embeddings.
  Full local mode still supports the optional real embedding model and
  configured provider/fallback. Changing only DOCUMIND_PUBLIC_INTERACTIVE
  back to 0 restores the previous read-only demo without changing source code.

API clients initialize a cookie by GET /api/documents, retain it, and send
`X-DocuMind-Session: 1` on writes/queries. Public uploads are raw
`application/pdf` bodies with an optional percent-encoded
`X-DocuMind-Filename` header. Do not include API keys in URLs.
