"""Local application and restricted read-only public demo."""
import os
import tempfile
import time
from collections import deque
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Literal
from starlette.concurrency import run_in_threadpool
from .embeddings import get_embedder
from .store import Store, MAX_BYTES
from .rag import Chunk, generate_answer, invalid_citations, ModelAPIError

class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    mode: Literal["dense","keyword","hybrid"] = "hybrid"
    document_ids: list[int] | None = Field(default=None, max_length=100)

def create_app(store=None, public_demo=None):
    demo = os.getenv("DOCUMIND_PUBLIC_DEMO", "0") == "1" if public_demo is None else public_demo
    if demo and store is not None:
        raise ValueError("Public demo must use its isolated sample database.")

    @asynccontextmanager
    async def lifespan(app):
        if demo:
            # Never open the configured private database in public mode.
            with tempfile.TemporaryDirectory(prefix="documind-demo-") as folder:
                app.state.store = Store(Path(folder) / "demo.db",
                    get_embedder(os.getenv("DOCUMIND_EMBEDDING", "hash")))
                sample = Path(__file__).resolve().parents[1] / "sample/os_notes.pdf"
                app.state.store.ingest(sample.name, sample.read_bytes())
                yield
        else:
            app.state.store = store if store is not None else Store(
                os.getenv("DOCUMIND_DB", "data/documind.db"),
                get_embedder(os.getenv("DOCUMIND_EMBEDDING", "hash")))
            yield
    app = FastAPI(title="DocuMind", version="2.1", lifespan=lifespan,
                  docs_url=None if demo else "/docs",
                  redoc_url=None if demo else "/redoc",
                  openapi_url=None if demo else "/openapi.json")
    requests = deque()

    @app.middleware("http")
    async def demo_guard(request: Request, call_next):
        if demo:
            method, path = request.method, request.url.path
            if method not in {"GET", "HEAD"} and not (
                method == "POST" and path in {"/api/search", "/api/ask"}
            ):
                return JSONResponse({"detail": "Public demo library is read-only."}, status_code=403)
            if method == "POST":
                try:
                    size = int(request.headers.get("content-length", "-1"))
                except ValueError:
                    size = -1
                if not 0 <= size <= 16_384:
                    return JSONResponse({"detail": "Query body must be at most 16 KiB with Content-Length."}, status_code=413)
                now = time.monotonic()
                while requests and requests[0] <= now - 60:
                    requests.popleft()
                if len(requests) >= 60:
                    return JSONResponse({"detail": "Demo busy. Try again in a minute."}, status_code=429,
                                        headers={"Retry-After": "60"})
                requests.append(now)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        if demo:
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self'; style-src 'self'; "
                "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
            )
            response.headers["Cache-Control"] = "no-store"
        return response

    def checked(request, q):
        try:
            return request.app.state.store.search(q.question,q.k,q.mode,q.document_ids)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/health")
    def health(request: Request):
        return {"status":"ok","embedding":request.app.state.store.embed.name, "public_demo":demo,
                "ai_enabled":not demo and bool(os.getenv("OPENROUTER_API_KEY") and os.getenv("OPENROUTER_MODEL"))}

    @app.get("/api/documents")
    def list_docs(request: Request):
        return request.app.state.store.documents()

    @app.post("/api/documents")
    async def upload(request: Request, file: UploadFile = File(...)):
        try:
            data = await file.read(MAX_BYTES+1)
            filename = (file.filename or "document.pdf").replace("\\","/").split("/")[-1][:180]
            return await run_in_threadpool(request.app.state.store.ingest, filename, data)
        except ValueError as exc:
            raise HTTPException(400,str(exc)) from exc
        finally:
            await file.close()

    @app.delete("/api/documents/{docid}")
    def delete(request: Request, docid: int):
        if not request.app.state.store.delete(docid):
            raise HTTPException(404,"Document not found")
        return {"deleted":docid}

    @app.post("/api/search")
    def search(request: Request, q: Query):
        return {"hits":checked(request,q),"mode":q.mode}

    @app.post("/api/ask")
    def ask(request: Request, q: Query):
        hits = checked(request,q)
        if not hits:
            return {"answer":"No matching evidence.","hits":[],"invalid_citations":[],
                    "generation_status":"no_evidence"}
        key = os.getenv("OPENROUTER_API_KEY")
        model = os.getenv("OPENROUTER_MODEL")
        fallback = os.getenv("OPENROUTER_FALLBACK_MODEL")

        def degraded(warning):
            return {"answer": None, "hits": hits,
                    "invalid_citations": [],
                    "generation_status": "unavailable",
                    "warning": warning}

        if demo:
            return degraded("Public demo: AI generation is disabled. Showing retrieved evidence.")
        if not key or not model:
            return degraded("AI is not configured. Showing retrieved evidence.")

        evidence = [(Chunk(h["filename"], h["page"], h["text"]),
                     h["cosine"] or 0) for h in hits]

        used_fallback = False
        try:
            answer = generate_answer(q.question, evidence, key, model)
        except ModelAPIError as exc:
            if not exc.retryable or not fallback or fallback == model:
                return degraded(f"{exc} Showing retrieved evidence.")
            try:
                answer = generate_answer(q.question, evidence, key, fallback)
                used_fallback = True
            except RuntimeError:
                return degraded("Both AI models unavailable. Showing retrieved evidence.")
        except RuntimeError:
            return degraded("AI response unavailable. Showing retrieved evidence.")

        return {"answer": answer, "hits": hits,
                "invalid_citations": invalid_citations(answer, len(hits)),
                "generation_status": "fallback" if used_fallback else "generated",
                "model_route": fallback if used_fallback else model}

    app.mount("/", StaticFiles(directory=Path(__file__).resolve().parents[1]/"static",html=True),name="ui")
    return app

app=create_app()
