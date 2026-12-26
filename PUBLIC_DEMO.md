# Restricted public demonstration

Local mode (default) retains your own document library and optional OpenRouter generation. It is unauthenticated and must stay on localhost.

Public mode is a separate read-only demonstration: an isolated temporary database seeded exclusively with the included sample PDF, no uploads/deletion, no external LLM generation even if credentials are configured, and a per-process global cap of 60 queries per rolling minute. Queries must have a Content-Length of at most 16 KiB. This is intentionally not a multi-user production deployment or a distributed rate limiter.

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

Set OPENROUTER_MODEL and optionally OPENROUTER_FALLBACK_MODEL in local mode. A transient upstream error can trigger at most one alternative model attempt. Permanent errors do not trigger fallback. If generation is unavailable, the response explicitly identifies the degraded state and preserves retrieved excerpts. Public mode never calls the provider.

## Answer rendering

The frontend parses a restricted answer format (bold, inline code, bullet and numbered lists) into DOM elements using text nodes. It does not parse raw HTML or arbitrary Markdown hyperlinks.
